// Fixed quantized SR graph: integer affine operations and float nonlinear boundaries.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>
#include "model.h"
volatile double observed_checksum=0;
[[gnu::noinline]] int infer(const std::vector<double>& x,std::vector<double>& out,int n){
 int clips=0;
 for(int p=0;p<n;++p){
  int32_t input[9],hidden[16];
  for(int i=0;i<9;++i){double q=std::nearbyint(x[p*10+i]/activation_scale);clips+=(q<0||q>255);input[i]=static_cast<int32_t>(std::clamp(q,0.,255.));}
  for(int h=0;h<16;++h){int32_t sum=0;for(int i=0;i<9;++i)sum+=input[i]*W1[i][h];double v=std::tanh(sum*activation_scale*S1[h]+B1[h]);hidden[h]=static_cast<int32_t>(std::clamp(std::nearbyint(v/hidden_scale),-127.,127.));}
  for(int k=0;k<4;++k){int32_t sum=0;for(int h=0;h<16;++h)sum+=hidden[h]*W2[h][k];out[p*4+k]=x[p*10+4]+sum*hidden_scale*S2[k]+B2[k];}
 }
 observed_checksum=out[0];return clips;
}
int main(int argc,char**argv){
 if(argc!=4)return 2;int n=std::stoi(argv[3]);if(n<=0||n>100000)return 2;
 std::vector<double>x(n*10),out(n*4);std::ifstream f(argv[1],std::ios::binary);f.read(reinterpret_cast<char*>(x.data()),x.size()*sizeof(double));if(!f||f.peek()!=EOF)return 3;
 for(auto v:x)if(!std::isfinite(v))return 3;
 for(int i=0;i<10;++i)infer(x,out,n);std::vector<double> times;
 for(int i=0;i<1000;++i){auto t=std::chrono::steady_clock::now();infer(x,out,n);times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());}
 int clips=infer(x,out,n);std::sort(times.begin(),times.end());std::ofstream o(argv[2],std::ios::binary);o.write(reinterpret_cast<char*>(out.data()),out.size()*sizeof(double));if(!o)return 4;
 std::cout<<"{\"median_ms\":"<<times[500]<<",\"p90_ms\":"<<times[900]<<",\"max_ms\":"<<times.back()<<",\"warmup\":10,\"repeats\":1000,\"clipped_samples\":"<<clips<<"}"<<std::endl;
}
