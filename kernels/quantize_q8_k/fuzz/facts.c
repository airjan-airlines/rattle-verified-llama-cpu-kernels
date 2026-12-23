// Facts about upstream's scalar code: (1) nearest_int against rintf on every float with |x| <= 4194303, and
// (2) what quantize_row_q8_K_ref does with tiny maxima, around 127/2^128. Build with -DNDEBUG for (2),
// since nearest_int asserts otherwise.
#include <stdio.h>
#include <stdlib.h>
#include "../../../oracle/oracle.h"
static float fb(uint32_t b){float f;memcpy(&f,&b,4);return f;}
static uint32_t bf(float f){uint32_t b;memcpy(&b,&f,4);return b;}
static void show(const char*what,float m){
  float x[256]; for(int i=0;i<256;i++) x[i]= i%3==0? m : i%3==1? -m/2 : 0; block_q8_K y; memset(&y,0x55,sizeof y);
  quantize_row_q8_K_ref(x,&y,256);
  int nz=0; for(int i=0;i<256;i++) nz+= y.qs[i]!=0;
  printf("%-34s max=%a (0x%08x) -127/max=%g d=%g (0x%08x) qs[0..2]=%d %d %d nonzero quants=%d bsums[0]=%d\n",what,m,bf(m),-127.f/m,y.d,bf(y.d),y.qs[0],y.qs[1],y.qs[2],nz,y.bsums[0]);
}
int main(void){
  uint32_t top=bf(4194303.f); long bad=0; 
  for(uint32_t s=0;s<2;s++) for(uint32_t b=0;b<=top;b++){ float f=fb(b|s<<31); if(nearest_int(f)!=(int)rintf(f)) bad++; }
  printf("nearest_int against rintf: %ld differences over all %u floats of size at most 4194303\n",bad,2*(top+1));
  uint32_t t=0x02fe0000;
  show("smallest subnormal",fb(1)); show("smallest normal",fb(0x00800000)); show("last that overflows, 127/2^128",fb(t)); show("next float up",fb(t+1)); show("its negative",-fb(t)); show("1e-30",1e-30f); show("largest float",fb(0x7f7fffff));
  show("NaN",NAN); show("infinity",INFINITY);
  // monotone: every float at or below t overflows, every one above does not
  long wrong=0; for(uint32_t b=1;b<=0x7f7fffff;b++) wrong += (isinf(127.f/fb(b)) != (b<=t));
  printf("127/x is infinite exactly for x <= 127/2^128: %ld exceptions over all positive finite floats\n",wrong);
}
