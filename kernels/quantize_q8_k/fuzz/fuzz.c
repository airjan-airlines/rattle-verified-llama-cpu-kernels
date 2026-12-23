// fuzz gen SEED ROWS > in; fuzz check IN OUT. Compares with llama.cpp's scalar code bit for bit, and measures the error.
// Build with -DNDEBUG, as a Release build is, or upstream's assert stops at tiny blocks.
#include <stdio.h>
#include <stdlib.h>
#include "../../../oracle/oracle.h"
static uint64_t s; static uint64_t rnd(void){ s^=s<<13; s^=s>>7; s^=s<<17; return s*0x2545F4914F6CDD1Dull; }
static double u01(void){ return (rnd()>>11)*0x1p-53; }
static float fb(uint32_t b){ float f; memcpy(&f,&b,4); return f; }
static uint32_t bf(float f){ uint32_t b; memcpy(&b,&f,4); return b; }
static float finite_bits(void){ for(;;){ float f=fb((uint32_t)rnd()); if(isfinite(f)) return f; } }
static float cut(double v){ float f=(float)v; return isfinite(f)?f:(v<0?-0x1.fffffep127f:0x1.fffffep127f); }
#define T 0x1.fcp-122f
static void block(float*x){
  int kind=rnd()%14; double scale=ldexp(1+u01(),(int)(rnd()%276)-149); if(rnd()%2) scale=ldexp(1+u01(),(int)(rnd()%24)-12);
  for(int i=0;i<256;i++) switch(kind){
    case 0: case 1: x[i]=cut(scale*(2*u01()-1)); break;                                             // uniform
    case 2: x[i]=cut(scale/4*(u01()+u01()+u01()+u01()+u01()+u01()-3)); break;                        // bell
    case 3: case 4: case 5:{ int k=(int)(rnd()%255)-127; x[i]=cut((k+0.5)*scale/127); uint32_t b=bf(x[i]); // ties and next to them
      int o=(int)(rnd()%5)-2; if(kind!=3 && (b&0x7fffffff)>8 && isfinite(fb(b+o))) x[i]=fb(b+o); break; }
    case 6: x[i]=rnd()%4? finite_bits():0; break;                                                   // any bits
    case 7: x[i]=fb((uint32_t)(rnd()%(1<<23))|(uint32_t)(rnd()%2)<<31); break;                         // subnormals
    case 8: x[i]=rnd()%2?0.0f:-0.0f; break;                                                         // zeros
    case 9: x[i]=rnd()%64?(rnd()%2?0.0f:-0.0f):cut(scale*(2*u01()-1)); break;                         // sparse
    case 10: x[i]=cut(rnd()%2?scale:-scale); break;                                                 // equal sizes, either sign
    case 11: x[i]=(float)(T*(2*u01()-1)*(1+u01())); break;                                          // around 127/2^128
    case 12: x[i]=(rnd()%2?1:-1)*fb(bf(T)-(uint32_t)(rnd()%3)+(i==200?(uint32_t)(rnd()%4):0)); break;       // the ends of it
    case 13: x[i]=cut(ldexp(2*u01()-1,(int)(rnd()%40)+88)); break; }                                    // up to the largest
  if(kind>=3&&kind<=5) x[rnd()%256]=cut(rnd()%2?scale:-scale);
  if(rnd()%8==0){ int at=rnd()%2?255:0; float m=0; for(int i=0;i<256;i++) if(fabsf(x[i])>fabsf(m)) m=x[i]; x[at]=-m; }  // the largest at an end
}
int main(int c,char**v){
  if(!strcmp(v[1],"gen")){
    s=strtoull(v[2],0,10)*0x9E3779B97F4A7C15ull|1; int rows=atoi(v[3]);
    for(int r=0;r<rows;r++){ uint32_t nb=r==0?0:1+rnd()%4; fwrite(&nb,4,1,stdout);
      for(uint32_t b=0;b<nb;b++){ float x[256]; block(x); fwrite(x,4,256,stdout);} }
    return 0; }
  FILE*in=fopen(v[2],"rb"),*got=fopen(v[3],"rb"); uint32_t nb; long blocks=0,normal=0,zero=0,tiny=0,bad=0,sign=0,broken=0,half=0; double worst=0,worst_u=0,worst_s=0;
  while(fread(&nb,4,1,in)==1) for(uint32_t b=0;b<nb;b++){
    float x[256]; if(fread(x,4,256,in)!=256) return 2; block_q8_K w,g; memset(&w,0x55,sizeof w);
    if(fread(&g.d,4,1,got)!=1||fread(g.qs,1,256,got)!=256||fread(g.bsums,2,16,got)!=16){ printf("output ends early\n"); return 1; }
    quantize_row_q8_K_ref(x,&w,256); blocks++;
    float p=0; for(int i=0;i<256;i++) if(fabsf(x[i])>fabsf(p)) p=x[i];
    int same_q=!memcmp(w.qs,g.qs,256), same_d=bf(w.d)==bf(g.d), same_b=!memcmp(w.bsums,g.bsums,32);
    if(p==0){ zero++; int z=1; for(int j=0;j<16;j++) z&=g.bsums[j]==0; if(!(same_q&&same_d&&z)) bad++; continue; }
    if(fabsf(p)<=T){ tiny++; if(!(same_q&&same_b&&w.d==0&&bf(g.d)==0)) bad++; if(!same_d) sign++; continue; }
    normal++; if(!(same_q&&same_d&&same_b)) bad++;
    for(int i=0;i<256;i++){ double e=fabs((double)g.d*g.qs[i]-x[i])/fabs((double)g.d); if(fabsf(p)>=0x1p-119f){ if(e>worst_u) worst_u=e; } else if(e>worst) worst=e;
      if(e>0.5) half++; if(g.qs[i]<-127) broken++; if(e>(fabsf(p)>=0x1p-119f?0.5+3*0x1p-18:0.5+9*0x1p-18)) broken++; }
    double r=fabs(127.0*g.d+p)/fabs((double)p); if(r>worst_s) worst_s=r; if(r>0x1p-21) broken++;
    for(int j=0;j<16;j++){ int t=0; for(int i=0;i<16;i++) t+=g.qs[16*j+i]; if(t!=g.bsums[j]) broken++; }
  }
  if(fgetc(got)!=EOF){ printf("output is too long\n"); return 1; }
  printf("%ld blocks: %ld usual, %ld of zeros, %ld tiny (%ld of them with upstream's d = -0 where ours is +0)\n",blocks,normal,zero,tiny,sign);
  printf("differences from upstream: %ld\nspec broken: %ld\n",bad,broken);
  printf("largest |d q - x| / |d|: %.9f from 2^-119 on (proved %.9f), %.9f below it (proved %.9f); above 1/2: %ld floats\n",worst_u,0.5+3*0x1p-18,worst,0.5+9*0x1p-18,half);
  printf("largest |127 d + p| / |p|: %.3g (proved %.3g)\n",worst_s,0x1p-21);
  return bad||broken; }
