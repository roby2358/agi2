// Compile with -O3 -march=native -fPIC -shared. All inputs are row-major.
#include <math.h>
#include <stdint.h>

// C and D contain up to eight columns, stored transposed with stride 16.
static double score(double k[16][16], const double *c, const double *d,
                    int r, int s, int m) {
    double sum = 0;
    for (int a=0; a<r; ++a) {
        double t[16] = {0};
        for (int p=0; p<m; ++p) {
            const double v = c[16*a+p];
            for (int q=0; q<16; ++q) t[q] += v*k[p][q];
        }
        for (int b=0; b<s; ++b) {
            double dot=0;
            for (int q=0; q<16; ++q) dot += t[q]*d[16*b+q];
            sum += dot*dot;
        }
    }
    return sum/sqrt((double)r*s);
}

// All five widths share a token Gram tile. Each next width multiplies
// by the next diagonal shift. Never construct ambient tensor products.
void compare(int start, int end, int count, int vocab, const int32_t *ids,
             const double *gram, const int32_t *rank, const double *coef,
             const double *bound, double *table, double *out) {
    double k[16][16];
    for (int i=start; i<end; ++i) {
        for (int v=0; v<vocab; ++v)
            for (int p=0; p<16; ++p)
                table[16*v+p]=gram[v*vocab+ids[16*i+p]];
        for (int j=0; j<i; ++j) {
            const double *g[16];
            for (int p=0;p<16;++p) {
                g[p]=table+16*ids[16*j+p];
                for(int q=0;q<16;++q) k[p][q]=g[p][q];
            }
            for (int n=0; n<5; ++n) {
                int m=16-n;
                double norm=0;
                if(n) {
                    for(int p=0;p<m;++p) {
                        double row=0;
                        for(int q=0;q<16;++q) {
                            // Right padding is ignored by zero coefficients.
                            double x = k[p][q]*(q<m ? g[p+n][q+n] : 0);
                            k[p][q]=x;
                            row+=x*x;
                        }
                        norm+=row;
                    }
                }
                int a=n*count+j,b=n*count+i;
                int r=rank[a],s=rank[b];
                if (!r || !s) continue;
                // ||C'KD||_F² <= ||C||_2² ||K||_F² ||D||_2².
                // Negative entries store a safe upper bound for discarded scores.
                double upper=norm*bound[a]*bound[b];
                double value = n && upper<0.6999999 ? -upper :
                    score(k,coef+128*a,coef+128*b,r,s,m);
                out[(n*(end-start)+i-start)*count+j]=value;
            }
        }
    }
}
