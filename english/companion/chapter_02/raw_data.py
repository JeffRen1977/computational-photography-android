"""Validated uncompressed 16-bit CFA TIFF/DNG subset for the local captures.

Tag interpretation: Adobe DNG Specification 1.7.1.0, raw IFD, ActiveArea,
CFAPattern/CFAPlaneColor, BlackLevelRepeatDim/BlackLevel and WhiteLevel.
This is deliberately not a general DNG developer or compressed-image decoder.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import struct
from collections import defaultdict
from pathlib import Path
import numpy as np


def crop_phase(cfa, x, y):
    """Four-letter CFA pattern seen at a crop origin offset by (x, y) from the CFA origin."""
    return "".join(cfa[((row + y) % 2) * 2 + (col + x) % 2] for row in range(2) for col in range(2))


def ifd(blob, offset, endian):
    if offset < 8 or offset + 2 > len(blob):
        raise ValueError("IFD offset out of bounds")
    count=struct.unpack_from(endian+'H',blob,offset)[0]
    if offset+2+12*count+4>len(blob):raise ValueError('truncated IFD')
    tags={};sizes={1:1,2:1,3:2,4:4,5:8,7:1,9:4,10:8,11:4,12:8}
    for i in range(count):
        pos=offset+2+12*i;tag,kind,n,value=struct.unpack_from(endian+'HHII',blob,pos)
        if kind not in sizes:continue
        size=n*sizes[kind];start=pos+8 if size<=4 else value
        if start+size>len(blob):raise ValueError(f'tag {tag} payload out of bounds')
        payload=blob[start:start+size]
        if kind in (1,7):values=list(payload)
        elif kind==2:values=payload.rstrip(b'\0').decode('utf-8','replace')
        elif kind in (5,10):
            numbers=struct.unpack(endian+('I' if kind==5 else 'i')*(2*n),payload)
            if any(numbers[j]==0 for j in range(1,len(numbers),2)):raise ValueError('zero rational denominator')
            values=[numbers[j]/numbers[j+1] for j in range(0,len(numbers),2)]
        else:values=list(struct.unpack(endian+{3:'H',4:'I',9:'i',11:'f',12:'d'}[kind]*n,payload))
        tags[tag]=values
    return tags


def decode(path):
    blob=path.read_bytes()
    if blob[:2] not in (b'II',b'MM'):raise ValueError('not TIFF')
    endian='<' if blob[:2]==b'II' else '>'
    if struct.unpack_from(endian+'H',blob,2)[0]!=42:raise ValueError('classic TIFF required')
    tags=ifd(blob,struct.unpack_from(endian+'I',blob,4)[0],endian)
    scalar=lambda tag,default=None:tags.get(tag,[default])[0]
    if (scalar(258),scalar(259),scalar(262),scalar(277,1),scalar(339,1))!=(16,1,32803,1,1):
        raise ValueError('reader supports only unsigned uncompressed 16-bit single-plane CFA')
    if 50712 in tags or 50715 in tags or 50716 in tags:raise ValueError('linearization/delta-black processing not implemented')
    if scalar(50711,1)!=1:raise ValueError('rectangular CFA required')
    width,height=scalar(256),scalar(257)
    if not 0<width*height<=100_000_000:raise ValueError('invalid dimensions')
    rows=scalar(278);offsets=tags[273];lengths=tags[279]
    if rows<=0 or len(offsets)!=math.ceil(height/rows) or len(offsets)!=len(lengths):raise ValueError('strip count mismatch')
    pieces=[]
    for i,(off,size) in enumerate(zip(offsets,lengths)):
        take=min(rows,height-i*rows)*width*2
        if size!=take or off+size>len(blob):raise ValueError('invalid strip size/bounds')
        pieces.append(np.frombuffer(blob,dtype=endian+'u2',count=take//2,offset=off))
    image=np.concatenate(pieces).reshape(height,width)
    active=tags.get(50829,[0,0,height,width]);top,left,bottom,right=active
    if not (0<=top<bottom<=height and 0<=left<right<=width):raise ValueError('invalid active rectangle')
    if tags.get(33421)!=[2,2] or tags.get(50713,[1,1])!=[2,2]:raise ValueError('2x2 CFA and black pattern required')
    colors=tags.get(50710,[0,1,2]);pattern=''.join('RGB'[colors[v]] for v in tags[33422])
    if pattern not in ('RGGB','BGGR','GRBG','GBRG'):raise ValueError('non-Bayer pattern')
    black=tags.get(50714,[0]);white=scalar(50717)
    if len(black)!=4 or not all(math.isfinite(b) and 0<=b<white<=65535 for b in black):raise ValueError('invalid levels')
    exif=ifd(blob,scalar(34665),endian) if 34665 in tags else tags
    return image,{'width':width,'height':height,'storage_bits':16,'white':white,'black':black,
                  'active_area':active,'cfa_at_active_origin':pattern,'byte_order':'little' if endian=='<' else 'big',
                  'exposure_ns':round(exif[33434][0]*1e9) if 33434 in exif else None,
                  'iso':exif.get(34855,[None])[0],'source_sha256':hashlib.sha256(blob).hexdigest()}


def metadata(path):
    result={}
    for line in path.read_text().splitlines():
        if '=' in line and not line.startswith('android.'):
            key,value=line.split('=',1);result[key.strip()]=value.strip()
    return result


def run(root,output,crop_size=32):
    output.mkdir(parents=True,exist_ok=True);records=[];statistics=[];groups=defaultdict(list)
    intervals={};discrepancies=[]
    for directory in sorted(root.glob('20*')):
        stamps=[]
        for path in sorted(directory.glob('*.dng')):
            image,info=decode(path);side=metadata(path.with_suffix('.txt'))
            timestamp=int(side['sensor_timestamp_ns'])
            if int(path.stem.rsplit('_',1)[1])!=timestamp:raise ValueError('filename/timestamp mismatch')
            matches=info['iso']==int(side['sensitivity_iso']) and info['exposure_ns'] is not None and abs(info['exposure_ns']-int(side['exposure_time_ns']))<=1
            if not matches:
                discrepancies.append({'frame':str(path.relative_to(root)), 'dng_iso':info['iso'],
                                      'result_iso':int(side['sensitivity_iso']), 'dng_exposure_ns':info['exposure_ns'],
                                      'result_exposure_ns':int(side['exposure_time_ns']),
                                      'disposition':'retain pixels for layout investigation; exclude calibration pairs'})
            stamps.append(timestamp);top,left,bottom,right=info['active_area']
            x=left+(right-left-crop_size)//2;y=top+(bottom-top-crop_size)//2
            tile=image[y:y+crop_size,x:x+crop_size].astype(float)
            phase=crop_phase(info['cfa_at_active_origin'],x-left,y-top)
            black=[info['black'][((r+y-top)%2)*2+(c+x-left)%2] for r in range(2) for c in range(2)]
            record={'source':str(path.relative_to(root.parent.parent.parent)), 'dataset':directory.name,
                    'timestamp_ns':timestamp,'iso':info['iso'],'exposure_ns':info['exposure_ns'],
                    'requested_iso':int(side['requested_iso']),'requested_exposure_ns':int(side['requested_exposure_ns']),
                    'clamped':side.get('clamped')=='true','metadata_agrees':matches,'source_contract':info,
                    'crop_origin_dng_xy':[x,y],'crop_origin_relative_to_active_xy':[x-left,y-top],
                    'cfa':phase,'black':black,'white':info['white'],'codes':tile.astype(int).tolist()}
            records.append(record)
            if matches:groups[(directory.name,info['iso'],info['exposure_ns'])].append(record)
            for r in range(2):
                for c in range(2):
                    values=tile[r::2,c::2];valid=values<info['white']
                    statistics.append({'dataset':directory.name,'frame':path.name,'phase':r*2+c,'color':phase[r*2+c],
                                       'iso':info['iso'],'exposure_ns':info['exposure_ns'],
                                       'mean_dn':float(values.mean()),'spatial_variance_dn2':float(values.var(ddof=1)),
                                       'black_dn':black[r*2+c],'saturated_fraction':float((~valid).mean())})
        stamps.sort();intervals[directory.name]={'median_interval_ns':int(np.median(np.diff(stamps))),
                                                'min_interval_ns':int(min(np.diff(stamps))),'frames':len(stamps)}
    pairs=[]
    for key,items in groups.items():
        if len(items)<2:continue
        a,b=items[0],items[1]
        if a['black']!=b['black'] or a['white']!=b['white'] or a['cfa']!=b['cfa']:continue
        aa=np.asarray(a['codes'],float);bb=np.asarray(b['codes'],float)
        for r in range(2):
            for c in range(2):
                x=aa[r::2,c::2];y=bb[r::2,c::2];valid=(x<a['white'])&(y<a['white'])
                if valid.sum()<16:continue
                delta=x[valid]-y[valid];mean=float(((x[valid]+y[valid])/2).mean()-a['black'][r*2+c])
                pairs.append({'dataset':key[0],'iso':key[1],'exposure_ns':key[2],'phase':r*2+c,
                              'pixels':int(valid.sum()),'mean_black_subtracted_dn':mean,
                              'pair_noise_variance_dn2':float(delta.var(ddof=1)/2),
                              'pair_mean_difference_dn':float(delta.mean()),'frame_a':a['source'],'frame_b':b['source']})
    for name,rows in [('frame-statistics.csv',statistics),('temporal-pairs.csv',pairs)]:
        with (output/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    pack={'version':'raw-crops-v1','crop_size':crop_size,'coordinate_basis':'DNG stored image; CFA/black origins relative to ActiveArea',
          'frames':records,'intervals':intervals,'limitations':'Crops are local observed pixels, not ground-truth color/radiance or a certified calibration. Distribution evidence remains pending.'}
    (output/'raw-crops.json').write_text(json.dumps(pack,indent=2)+'\n')
    summary={'decoded_frames':len(records),'phase_statistics':len(statistics),'paired_phase_rows':len(pairs),'intervals':intervals,
             'patterns':sorted({r['cfa'] for r in records}),'source_dimensions':sorted({(r['source_contract']['width'],r['source_contract']['height']) for r in records}),
             'metadata_checks':{'filename_timestamps_match':True,'exposure_iso_agreement_frames':len(records)-len(discrepancies),'discrepancies':discrepancies},
             'noise_fit_suitability':'Temporal differences remove fixed texture under stationary/equal-response assumptions. Pair mean differences and clipping must be examined; no certified full-sensor noise calibration is claimed.'}
    (output/'validation.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]/'data/captures');p.add_argument('--output',type=Path,required=True);args=p.parse_args();run(args.root,args.output)
