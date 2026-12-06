#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../../src/kolibri/packed_attention.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(e) do { if ((e) != hipSuccess) std::abort(); } while (0)
template<class T> T* device(size_t n) { T* p; CHECK(hipMalloc(&p,n*sizeof(T))); return p; }
template<class T> T* upload(const std::vector<T>& a) { auto p=device<T>(a.size()); CHECK(hipMemcpy(p,a.data(),a.size()*sizeof(T),hipMemcpyHostToDevice)); return p; }

void run(int rows, int n, int first, bool ring) {
    constexpr int H=48, G=4, D=128;
    std::vector<float> q(H*D), ref(H*D), got(H*D);
    std::vector<__half> k(G*rows*D), v(k.size());
    unsigned seed=7;
    auto rnd=[&]{seed=1664525u*seed+1013904223u; return float(int(seed>>16)-32768)/32768;};
    for (auto& x:q) x=rnd()*3;
    for (size_t i=0;i<k.size();++i) { k[i]=__float2half(rnd()); v[i]=__float2half(rnd()); }
    std::vector<double> s(n);
    for (int h=0;h<H;++h) {
        auto ix=[&](int p){ return size_t(h/12*rows + (ring ? (first+p)%rows : first+p))*D; };
        for(int p=0;p<n;++p) { double dot=0; for(int d=0;d<D;++d) dot+=double(q[h*D+d])*__half2float(k[ix(p)+d]); s[p]=dot/std::sqrt(double(D)); }
        const double mx=*std::max_element(s.begin(),s.end()); double sum=0;
        for(auto& x:s) { x=std::exp(x-mx); sum+=x; }
        for(int d=0;d<D;++d) { double val=0; for(int p=0;p<n;++p) val+=s[p]*__half2float(v[ix(p)+d]); ref[h*D+d]=float(val/sum); }
    }
    auto dq=upload(q); auto dk=upload(k); auto dv=upload(v); auto out=device<float>(H*D);
    auto score=device<float>(H*n); auto packed=device<float>(G*16*n);
    strata::kolibri::packed_attention::launch(dq,dk,dv,score,packed,out,rows,n,first,ring,1/std::sqrt(float(D)),nullptr);
    CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize()); CHECK(hipMemcpy(got.data(),out,got.size()*sizeof(float),hipMemcpyDeviceToHost));
    float error=0;
    for(size_t i=0;i<got.size();++i) { if(!std::isfinite(got[i])) std::abort(); error=std::max(error,std::fabs(got[i]-ref[i])); }
    std::printf("rows=%d visible=%d first=%d ring=%d max_abs=%g\n",rows,n,first,ring,error);
    if(error>2e-6f) std::abort(); // synthetic, independent FP64 oracle; not a model accuracy gate
    hipEvent_t a,b; CHECK(hipEventCreate(&a)); CHECK(hipEventCreate(&b)); CHECK(hipEventRecord(a));
    for(int i=0;i<100;++i) strata::kolibri::packed_attention::launch(dq,dk,dv,score,packed,out,rows,n,first,ring,1/std::sqrt(float(D)),nullptr);
    CHECK(hipGetLastError()); CHECK(hipEventRecord(b)); CHECK(hipEventSynchronize(b)); float ms;
    CHECK(hipEventElapsedTime(&ms,a,b)); std::printf("  score+packed_softmax+value %.2f us\n",10*ms);
    CHECK(hipEventDestroy(a)); CHECK(hipEventDestroy(b));
    CHECK(hipFree(dq)); CHECK(hipFree(dk)); CHECK(hipFree(dv)); CHECK(hipFree(out)); CHECK(hipFree(score)); CHECK(hipFree(packed));
}
int main() { run(513,1,0,true); run(513,512,0,true); run(513,513,0,true); run(513,513,1,true); run(513,513,512,true); run(12288,8191,0,false); run(32768,32768,0,false); }
