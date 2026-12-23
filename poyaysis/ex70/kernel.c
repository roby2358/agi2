// One ex67 head. Keep only the last 16 projected spans in a ring.
#include <math.h>
void head(int size, int vocab, int n, int rank, const int* ids,
                     const int* pos, const double* gram, const int* source,
                     const double* coef, double* out) {
    double z[16][16] = {};
    for(int t=0;t<size;t++){
        if(pos[t]<n-1){out[t]=0;continue;}
        double* query=z[t%16];
        for(int r=0;r<rank;r++) query[r]=0.;
        for(int j=0;j<17-n;j++){
            double dot=1;
            for(int k=0;k<n;k++)
                dot*=gram[ids[t-n+1+k]*vocab+source[j+k]];
            for(int r=0;r<rank;r++) query[r]+=dot*coef[j*rank+r];
        }
        double num=0,den=0;
        for(int lag=0;lag<=(pos[t]<15 ? pos[t]-n+1 : 16-n);lag++){
            const double* key=z[(t-lag)%16];
            double score=0;
            for(int r=0;r<rank;r++) score+=query[r]*key[r];
            double weight=exp(score);
            num+=weight*key[0];
            den+=weight;
        }
        out[t]=num/den;
    }
}
