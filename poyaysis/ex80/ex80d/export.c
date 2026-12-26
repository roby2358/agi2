// Build-time only. With an argument, serve reference distributions for tests.
#include "daughter.c"

static void emit(const double *a, size_t n) {
    if (fwrite(a, sizeof(double), n, stdout) != n) exit(2);
}
#define PUT(a) emit((const double *)(a), sizeof(a) / sizeof(double))

static void columns(const SignedColumn *c, int n) {
    for (int i=0; i<n; ++i)
        for (int j=0; j<AUG; ++j) {
            double coefficient=c[i].scale*c[i].code[j];
            emit(&coefficient,1);
        }
}

static void snapshot(void) {
    PUT(embed); PUT(readout); PUT(w_bias);
    PUT(w_position_0); PUT(w_position_1); PUT(w_position_2);
    for (int l=0;l<2;l++) for (int i=0;i<V;i++) {
        double g=labels[l][i]; emit(&g,1);
    }
    for (int i=0;i<2;i++) {
        PUT(tables[i].left); PUT(tables[i].right); PUT(tables[i].values);
        PUT(means[i].left); PUT(means[i].right); PUT(means[i].values);
        PUT(means[i].code); PUT(value_basis[i]);
    }
    for(int l=0;l<2;l++) for(int k=0;k<2;k++) {
        Routes *r=&routes[l][k];
        for(int i=0;i<D;i++) for(int j=0;j<D;j++) {
            double u=r->code[i][j]*r->scale[i][r->partition?ff_path[j]:0];
            emit(&u,1);
        }
    }
    PUT(lift); PUT(restore);
    for(int i=0;i<2;i++) {
        columns(reduced[i].prev,AUG); columns(reduced[i].curr,AUG);
        columns(reduced[i].value,RANK);
    }
    PUT(theme_bias); PUT(w_pointer_q); PUT(w_pointer_k);
    for(int i=0;i<FIELDS;i++)
        emit(copy_rules[i], i>=PAIR_START && i<ROLE_PAIR ? CELLS : V+1);
}

int main(int argc,char **argv) {
    daughter_init();
    mode=DISCRETE;
    prepare_pointer(w_pointer_q,w_pointer_k,w_position_2);
    if(argc==1) snapshot();
    else {
        int n=atoi(argv[1]);
        if(n<1 || n>T) return 1;
        while(fread(ids,sizeof(int),n,stdin)==(size_t)n) {
            for(int i=0;i<n;i++) if(ids[i]<0 || ids[i]>=V) return 1;
            forward(n,0);
            emit(lp[0],n*V);
        }
    }
    return 0;
}
