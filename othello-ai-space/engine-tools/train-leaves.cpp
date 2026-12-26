// Trains the value nets on leaves of the search tree (records P u64, O u64, target f32, meta u32; <data>/pos.bin and <data>/rnd.bin).
// Usage: NET=<out> LG=6 LB=.03 MIN=40 OW=.4 train-leaves <data> <epochs> <K> <M> 0 0 8 -   (LG: scale of the logistic loss in discs,
// LB: share of squared loss, MIN: rarer slots stay 0, OW: weight of rnd.bin, QE/QN: rounding step and epochs of rounding-aware training)
#include "nn-common.hpp"
static const float YS=16;
static u64 stab(u64 P){u64 s=P&0x8100000000000081ULL;if(!s)return 0;for(;;){const u64 L=0xfefefefefefefefeULL,R=0x7f7f7f7f7f7f7f7fULL;const u64 n=P&(((s<<1)&L)|((s>>1)&R)|0x8181818181818181ULL)&((s<<8)|(s>>8)|0xff000000000000ffULL)&(((s<<9)&L)|((s>>9)&R)|0xff818181818181ffULL)&(((s<<7)&R)|((s>>7)&L)|0xff818181818181ffULL);if(n==s)return s;s=n;}}
static const int NXX=9;static int O_Q,O_S1,O_S2,O_C,TOT;
static inline void fx(u64 P,u64 O,int*f){feats(P,O,f);const u64 E=~(P|O);const u64 q[4]={0x0f0f0f0fULL,0xf0f0f0f0ULL,0x0f0f0f0f00000000ULL,0xf0f0f0f000000000ULL};int p=0,n=0;for(int i=0;i<4;++i)n+=pc(E&q[i])&1;p=n*4;
 // playable empties parity: empties the opponent cannot play / mover cannot play
 const u64 a=get_moves(P,O),b=get_moves(O,P);f[NI+5]=O_Q+n*4+(pc(E)&1)*2+(pc(E&~b&a)>0);f[NI+6]=O_S1+std::min(31,pc(stab(P)));f[NI+7]=O_S2+std::min(31,pc(stab(O)));const u64 C=0x8100000000000081ULL;f[NI+8]=O_C+std::min(3,pc(a&C))*4+std::min(3,pc(b&C));(void)p;}
int main(int c,char**a){build();omp_set_num_threads(getenv("THREADS")?atoi(getenv("THREADS")):8);O_Q=NFEAT_SLOTS;O_S1=O_Q+20;O_S2=O_S1+32;O_C=O_S2+32;TOT=O_C+16;
 const double ep=atof(a[2]);const int K=atoi(a[3]),M=atoi(a[4]),act=atoi(a[5]),ex=atoi(a[6]),NST=atoi(a[7]);std::vector<int>B;if(a[8][0]!='-')for(char*t=strtok(a[8],",");t;t=strtok(0,","))B.push_back(atoi(t));const int PH=B.size()+1,NF=NI+(ex?NXX:NX);const size_t DS=M*(K+2);
 int sg[65],ph[65];for(int d=0;d<65;++d){sg[d]=NST==8?stageOf(d):std::max(0,std::min(NST-1,(d-4)*NST/60));ph[d]=0;for(int b:B)ph[d]+=d>=b;}
 std::mt19937 rng(5);std::normal_distribution<float>N(0,1);std::vector<float>E(size_t(PH)*TOT*K),G(E.size(),1e-3f),D(NST*DS);{std::vector<float>e0(size_t(TOT)*K);for(auto&x:e0)x=.03f*N(rng);for(int p=0;p<PH;++p)memcpy(&E[size_t(p)*TOT*K],e0.data(),4*e0.size());for(size_t s=0;s<size_t(NST);++s)for(size_t i=0;i<DS;++i)D[s*DS+i]=i<size_t(M*K)?N(rng)/std::sqrt(K):i<size_t(M*K+M)?.3f:.3f*N(rng);for(int s=1;s<NST;++s)memcpy(&D[s*DS],&D[0],4*DS);}
 Data d=loadData(a[1],1);{std::vector<uint32_t>t;for(auto i:d.tr){int n=pc(d.r[i].P|d.r[i].O);if(n>=8&&n<=63)t.push_back(i);}d.tr.swap(t);}
 const float WT=getenv("WT")?atof(getenv("WT")):0,SQ=getenv("SQ")?atof(getenv("SQ")):0,OW=getenv("OW")?atof(getenv("OW")):1; // WT: weight 1/(1+(t/WT)^2); SQ: targets squashed as SQ*tanh(t/SQ); OW: weight of the old (rnd) records
 const float LG=getenv("LG")?atof(getenv("LG")):0,LA=getenv("LA")?atof(getenv("LA")):1,LB=getenv("LB")?atof(getenv("LB")):0,HD=getenv("HD")?atof(getenv("HD")):0;auto sgm=[](float x){return 1/(1+std::exp(-x));}; // LG: logistic loss with this scale (discs), HD: share of the hard result, LB: some squared loss
 if(SQ>0)for(auto&x:d.r)x.target=SQ*std::tanh(x.target/SQ);const size_t N0=d.r.size()-load(std::string(a[1])+"/rnd.bin").size();
 if(getenv("SUB")){const size_t q=atof(getenv("SUB"))*d.tr.size();std::shuffle(d.tr.begin(),d.tr.end(),rng);d.tr.resize(q);}
 std::vector<float>m(D.size()),v(D.size());std::vector<int>tt(NST);const size_t n=d.tr.size(),tot=n*ep;double t0=now();size_t dn=0;
 // MIN: slots rarer than this in the training set stay 0. QE: last QN epochs train with values rounded to QE x rms steps (what pack stores).
 const int MIN=getenv("MIN")?atoi(getenv("MIN")):0;const double QE=getenv("QE")?atof(getenv("QE")):0;const int QN=getenv("QN")?atoi(getenv("QN")):3;std::vector<char>off(size_t(PH)*TOT,0);if(MIN){std::vector<uint32_t>ct(off.size());for(auto i:d.tr){int f[64];auto&r=d.r[i];fx(r.P,r.O,f);int p=ph[f[NI+4]-O_D];for(int j=0;j<NI;++j)ct[size_t(p)*TOT+f[j]]++;}size_t kp=0;for(int p=0;p<PH;++p)for(int i=0;i<NSLOT;++i){size_t x=size_t(p)*TOT+i;if(int(ct[x])<MIN){off[x]=1;for(int k=0;k<K;++k)E[x*K+k]=0;}else kp++;}printf("kept slots %zu\n",kp);}
 float st[64],is[64];bool qt=false;auto steps=[&]{for(int k=0;k<K;++k){double q=0;long n=0;for(int p=0;p<PH;++p)for(int i=0;i<NSLOT;++i){float x=E[(size_t(p)*TOT+i)*K+k];if(!off[size_t(p)*TOT+i])q+=x*x,n++;}st[k]=QE*std::sqrt(q/n);is[k]=1/st[k];}};
 auto rd=[&](float x,int k){return qt?std::nearbyint(x*is[k])*st[k]:x;};
 auto ev=[&](const Rec&r){int f[64];fx(r.P,r.O,f);int q=f[NI+4]-O_D;const float*e0=&E[size_t(ph[q])*TOT*K],*W=&D[sg[q]*DS];float ac[64]={};for(int j=0;j<NF;++j)for(int k=0;k<K;++k)ac[k]+=rd(e0[size_t(f[j])*K+k],k);float y=0;for(int i=0;i<M;++i){float o=W[M*K+i];for(int k=0;k<K;++k)o+=W[i*K+k]*ac[k];o=std::min(1.f,std::max(0.f,o));y+=(act?o*o:o)*W[M*K+M+i];}return YS*y;};
 auto show=[&](const char*tag){for(int q=0;q<2;++q){static const int lo[]={14,22,28,32,36,40,44,48,52,57};double s[9]={},w[9]={},A=0;long nn[9]={},nw[9]={},an=0;
#pragma omp parallel for reduction(+:s[:9],w[:9],nn[:9],nw[:9],A,an)
  for(size_t i=0;i<d.va[q].size();++i){auto&r=d.r[d.va[q][i]];int g=pc(r.P|r.O);if(g<14||g>=57)continue;int z=0;while(g>=lo[z+1])z++;float e=ev(r)-r.target;s[z]+=e*e;nn[z]++;A+=e*e;an++;if(std::fabs(r.target)<=10){w[z]+=e*e;nw[z]++;}}
  double W=0;long wn=0;for(int z=0;z<9;++z)W+=w[z],wn+=nw[z];printf("%s %s all %.3f close %.3f |",tag,q?"rnd":"pos",std::sqrt(A/an),std::sqrt(W/wn));for(int z=0;z<9;++z)printf(" %.2f",std::sqrt(s[z]/nn[z]));puts("");}fflush(stdout);};
 auto win=[&](std::vector<std::pair<float,float>>&z){ // fitted logistic loss of win/draw/loss (bits), by stage: early 14-31, middle 32-43 discs, late 44-56
  double b=1e9;for(double k=.03;k<1.2;k*=1.08){double l=0;for(auto&[y,t]:z){double p=1/(1+std::exp(-k*y)),w=t>.5?1:t<-.5?0:.5;p=std::min(1-1e-6,std::max(1e-6,p));l-=w*std::log2(p)+(1-w)*std::log2(1-p);}b=std::min(b,l/z.size());}return b;};
 if(getenv("DUMP")){FILE*f=fopen(getenv("DUMP"),"w");int k=0;for(auto i:d.va[0]){auto&r=d.r[i];int g=pc(r.P|r.O);if(g<14||g>=57||k++%2)continue;char b[65]={};for(int q=0;q<64;++q)b[q]=r.P>>q&1?'X':r.O>>q&1?'O':'-';fprintf(f,"%s %g %d\n",b,r.target,g);}fclose(f);return 0;}
 auto show2=[&]{std::vector<std::pair<float,float>>z[4];for(auto i:d.va[0]){auto&r=d.r[i];int g=pc(r.P|r.O);if(g<14||g>=57)continue;std::pair<float,float>q(ev(r),r.target);z[3].push_back(q);z[g<32?0:g<44?1:2].push_back(q);}printf("   pos win loss %.4f | %.4f %.4f %.4f\n",win(z[3]),win(z[0]),win(z[1]),win(z[2]));fflush(stdout);};
 for(int e=0;e<std::ceil(ep);++e){if(QE>0&&!qt&&e>=std::ceil(ep)-QN){steps();show("before rounding");show2();qt=true;show("rounded");show2();}std::shuffle(d.tr.begin(),d.tr.end(),rng);const size_t n1=std::min(n,tot-size_t(e)*n);
#pragma omp parallel
 {std::vector<float>g(NST*DS);std::vector<int>cn(NST);float lr=1;size_t loc=0;
#pragma omp for schedule(static)
 for(size_t i=0;i<n1;++i){if(i+8<n)__builtin_prefetch(&d.r[d.tr[i+8]]);if(loc++%4096==0){size_t x;
#pragma omp atomic capture
  {x=dn;dn+=4096;}
  lr=std::max(.01f,1-float(x)/tot);}
  const Rec&r=d.r[d.tr[i]];int f[64];fx(r.P,r.O,f);int q=f[NI+4]-O_D,s=sg[q];float*e0=&E[size_t(ph[q])*TOT*K],*g0=&G[size_t(ph[q])*TOT*K];alignas(32)float ac[64]={},da[64]={},z[128],h[128];
  for(int j=0;j<NF;++j){const float*x=e0+size_t(f[j])*K;if(qt)for(int k=0;k<K;++k)ac[k]+=std::nearbyint(x[k]*is[k])*st[k];else for(int k=0;k<K;++k)ac[k]+=x[k];}
  const float*W=&D[s*DS];float y=0;for(int u=0;u<M;++u){float o=W[M*K+u];for(int k=0;k<K;++k)o+=W[u*K+k]*ac[k];z[u]=o;h[u]=std::min(1.f,std::max(0.f,o));y+=(act?h[u]*h[u]:h[u])*W[M*K+M+u];}
  const float er=(LG>0?LA*(sgm(y*YS/LG)-(1-HD)*sgm(r.target/LG)-HD*(r.target>.5f?1.f:r.target<-.5f?0.f:.5f))+LB*(y-r.target/YS):y-r.target/YS)*(WT>0?1/(1+r.target*r.target/(WT*WT)):1)*(d.tr[i]>=N0?OW:1);float*gs=&g[s*DS];for(int u=0;u<M;++u){gs[M*K+M+u]+=er*(act?h[u]*h[u]:h[u]);if(z[u]>0&&z[u]<1){float dz=er*W[M*K+M+u]*(act?2*h[u]:1);gs[M*K+u]+=dz;for(int k=0;k<K;++k){da[k]+=dz*W[u*K+k];gs[u*K+k]+=dz*ac[k];}}}
  for(int j=0;j<NF;++j){if(off[size_t(ph[q])*TOT+f[j]])continue;float*x=e0+size_t(f[j])*K,*gg=g0+size_t(f[j])*K;for(int k=0;k<K;++k){gg[k]+=da[k]*da[k];x[k]-=.03f*lr*(da[k]/std::sqrt(gg[k])+1e-4f*x[k]);}}
  if(++cn[s]==32){cn[s]=0;int t=++tt[s];float c1=1-std::pow(.9f,float(t)),c2=1-std::pow(.999f,float(t));float*w=&D[s*DS],*mm=&m[s*DS],*vv=&v[s*DS];for(size_t u=0;u<DS;++u){float G_=gs[u]/32;gs[u]=0;mm[u]=.9f*mm[u]+.1f*G_;vv[u]=.999f*vv[u]+.001f*G_*G_;w[u]-=.001f*lr*(mm[u]/c1)/(std::sqrt(vv[u]/c2)+1e-7f);}}
 }}}
 char tg[200];snprintf(tg,200,"K%d M%d act%d ex%d st%d ph%d %.0fs",K,M,act,ex,NST,PH,now()-t0);show(tg);show2();
 if(getenv("NET")){std::string o=getenv("NET");FILE*f=fopen((o+".net").c_str(),"wb");int h[4]={K,M,0x3ff,NFEAT_SLOTS};fwrite(h,4,4,f);std::vector<float>Q(size_t(NFEAT_SLOTS)*K);for(size_t i=0;i<Q.size();++i)Q[i]=rd(E[i],i%K);fwrite(Q.data(),4,Q.size(),f);fwrite(D.data(),4,D.size(),f);fclose(f);if(qt){f=fopen((o+".st").c_str(),"wb");fwrite(st,4,K,f);fclose(f);}}
 if(c>9){FILE*f=fopen(a[9],"wb");int h[8]={K,M,act,ex,NST,PH,TOT,0};for(int i=0;i<PH-1;++i)h[7]|=B[i]<<(8*i);fwrite(h,4,8,f);fwrite(E.data(),4,E.size(),f);fwrite(D.data(),4,D.size(),f);fclose(f);}}
