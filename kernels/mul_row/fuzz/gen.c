// gen SEED CASES IN WANT: rows of weights as bytes and rows of f32s, with llama.cpp's scalar answer to each:
// quantize_row_q8_K_ref, then ggml_vec_dot_q{4,6}_K_q8_K_generic. A case: the format (4 or 6), the number of blocks,
// the bytes, the floats. All halves are finite and each |x| is at most 2^70, as the contracts demand.
// Upstream's quants follow each answer.
// Built with -DNDEBUG, as a Release build is, or upstream's assert stops at tiny blocks.
#include <stdio.h>
#include <stdlib.h>
#include "../../../oracle/oracle.h"
#define MOST 0x1p70f
#define T 0x1.fcp-122
static uint64_t s; static uint64_t rnd(void){ s^=s<<13; s^=s>>7; s^=s<<17; return s*0x2545F4914F6CDD1Dull; }
static double u01(void){ return (rnd()>>11)*0x1p-53; }
static float fb(uint32_t b){ float f; memcpy(&f,&b,4); return f; }
static uint32_t bf(float f){ uint32_t b; memcpy(&b,&f,4); return b; }
static float cut(double v){ return v>MOST?MOST:v<-MOST?-MOST:(float)v; }
static float any(void){ for(;;){ float f=fb((uint32_t)rnd()); if(isfinite(f)&&fabsf(f)<=MOST) return f; } }
static const uint16_t special[]={0,0x8000,1,0x8001,0x3ff,0x83ff,0x400,0x7bff,0xfbff,0x3c00,0xbc00};
static uint16_t half(void){ for(;;){ uint16_t h=rnd()%4?rnd():special[rnd()%11]; if((h>>10&31)!=31) return h; } }
static void put(uint8_t*b,uint16_t h){ b[0]=h&255; b[1]=h>>8; }
static void weights(int f,uint8_t*b){
  int size=f==4?144:210, kind=rnd()%8, one=rnd()&255;
  for(int i=0;i<size;i++) b[i]=kind<4?rnd():kind==4?255:kind==5?0:kind==6?128:one;
  if(f==4){ put(b,half()); put(b+2,half()); if(rnd()%2){ put(b,0x1000+rnd()%0x800); put(b+2,0x1000+rnd()%0x1000); } }   // half of them of a usual size
  else { put(b+208,half()); if(rnd()%2) put(b+208,0x0800+rnd()%0x800); }
}
static void floats(const float*w,float*x){
  int kind=rnd()%15; double scale=ldexp(1+u01(),(int)(rnd()%219)-149); if(rnd()%2) scale=ldexp(1+u01(),(int)(rnd()%24)-12);
  for(int i=0;i<256;i++) switch(kind){
    case 0: case 1: x[i]=cut(scale*(2*u01()-1)); break;                                             // uniform
    case 2: case 3: x[i]=cut(scale/4*(u01()+u01()+u01()+u01()+u01()+u01()-3)); break;                // bell
    case 4: { int k=(int)(rnd()%255)-127; x[i]=cut((k+0.5)*scale/127); break; }                       // ties
    case 5: case 6: { int k=(int)(rnd()%253)-126; x[i]=cut((k+(w[i]<0?-0.499:0.499))*scale/127); break; } // each loss with its weight's sign: the worst case
    case 7: x[i]=rnd()%4?any():0; break;                                                          // any bits
    case 8: x[i]=fb((uint32_t)(rnd()%(1<<23))|(uint32_t)(rnd()%2)<<31); break;                         // subnormals
    case 9: x[i]=rnd()%2?0.0f:-0.0f; break;                                                         // zeros
    case 10: x[i]=rnd()%64?0.0f:cut(scale*(2*u01()-1)); break;                                       // sparse
    case 11: x[i]=cut(rnd()%2?scale:-scale); break;                                                 // equal sizes
    case 12: x[i]=(float)(T*(2*u01()-1)*(1+u01())); break;                                          // around the blocks that become zeros
    case 13: x[i]=rnd()%2?MOST:-MOST; break;                                                        // the largest allowed
    case 14: x[i]=w[i]<0?-cut(scale):cut(scale); break; }                                           // no cancelling
  if(kind>=4&&kind<=6) x[rnd()%256]=cut(rnd()%2?scale:-scale);
}
// All but the first pair cancel in the block, by docs/SPEC_AUDIT.md, at a random scale. The answer is tiny beside its terms.
static void cancel(int f,uint8_t*b,float*x){
  uint16_t d=(uint16_t)((1+rnd()%28)<<10); float t=ldexpf(1,(int)(rnd()%80)-47); memset(b,0,f==4?144:210);
  if(f==4){ put(b,d); memset(b+4,255,4); b[4]=193; memset(b+12,15,4); memset(b+16,255,128); memset(b+16,241,32); }
  else { memset(b,1,16); memset(b+128,255,64); memset(b+128,254,16); memset(b+192,64,16); b[192]=1; put(b+208,d); }
  for(int i=0;i<256;i++) x[i]=(i==0?-126:i%2?127:-127)*t;
}
int main(int c,char**v){
  s=strtoull(v[1],0,10)*0x9E3779B97F4A7C15ull|1; int cases=atoi(v[2]); FILE*in=fopen(v[3],"wb"),*want=fopen(v[4],"wb"); (void)c;
  for(int r=0;r<cases;r++){
    uint32_t f=r%2?6:4, nb=r<2?0:r<4?512:1+rnd()%(rnd()%8?4:16); int n=nb*256, size=f==4?144:210;
    uint8_t*w=malloc(nb*size+1); float*x=malloc(n*4+4),*e=malloc(n*4+4); block_q8_K*y=malloc((nb+1)*sizeof*y); memset(y,0x55,(nb+1)*sizeof*y);
    for(uint32_t b=0;b<nb;b++) weights(f,w+b*size);
    if(f==4) dequantize_row_q4_K((void*)w,e,n); else dequantize_row_q6_K((void*)w,e,n);
    for(uint32_t b=0;b<nb;b++) floats(e+256*b,x+256*b);
    if(r%12>=10) for(uint32_t b=0;b<nb;b++) cancel(f,w+b*size,x+256*b);
    if(r%7==5&&nb>1) for(int i=0;i<n-256;i++) x[i]=0;          // only the last block counts
    float o=0; quantize_row_q8_K_ref(x,y,n);
    if(f==4) ggml_vec_dot_q4_K_q8_K_generic(n,&o,0,w,0,y,0,1); else ggml_vec_dot_q6_K_q8_K_generic(n,&o,0,w,0,y,0,1);
    fwrite(&f,4,1,in); fwrite(&nb,4,1,in); fwrite(w,size,nb,in); fwrite(x,4,n,in); fwrite(&o,4,1,want); fwrite(y,sizeof*y,nb,want);
    free(w); free(x); free(e); free(y); }
  return fclose(in)|fclose(want); }
