#include <stdio.h>
#include "oracle/oracle.h"
int main(void) {
    block_q4_K a = {0};
    block_q6_K b = {0};
    a.d = b.d = 0x1400; // 2^-10
    memset(a.scales, 63, 4);
    a.scales[0] = 1;
    memset(a.scales+8, 15, 4);
    for(int i=0;i<4;i++) a.scales[i] |= 192;
    memset(a.qs, 255, 128);
    memset(a.qs, 241, 32);
    memset(b.scales, 64, 16);
    b.scales[0] = 1;
    memset(b.ql, 1, 16);
    memset(b.qh, 255, 64);
    memset(b.qh, 254, 16);
    float x[256], w[256], r;
    block_q8_K y;
    for(int i=0;i<256;i++) x[i]=(i==0?-126:i%2?127:-127)/128.f;
    quantize_row_q8_K_ref(x,&y,256);
    assert(y.d==-1.f/128);
    for(int i=0;i<256;i++) assert(y.d*y.qs[i]==x[i]);
    for(int k=4;k<=6;k+=2){
        if(k==4){
            dequantize_row_q4_K(&a,w,256);
            ggml_vec_dot_q4_K_q8_K_generic(256,&r,0,&a,0,&y,0,1);
        } else {
            dequantize_row_q6_K(&b,w,256);
            ggml_vec_dot_q6_K_q8_K_generic(256,&r,0,&b,0,&y,0,1);
        }
        for(int i=0;i<256;i++) assert(w[i]*1024==(k==4?(i<32?1:945):(i<16?1:1024)));
        printf("Q%d %a\n",k,r);
        assert(r==0x1p-17f);
    }
}
