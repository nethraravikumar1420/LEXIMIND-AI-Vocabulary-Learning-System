#define main lm_main
#include "../src/leximind.cpp"
#undef main
#include <cstdio>
int main(){
  // Replays the pretraining routine of leximind.cpp and logs the first 10 training days of learner 1
  double w[6]={0,0,0,0,0,0};
  { LexiMind m(5000,w,0.05);
    printf("DAYLOG\n");
    for(int d=1;d<=10;d++){ m.day=d; vector<int> it=m.plan(8);
      int n=0,c=0; double ll=0;
      for(size_t q=0;q<it.size();q++){int i=it[q];
        if(!m.W[i].taught) m.teach(i);
        else{ double p=m.predict(i); bool ok=m.simAnswer(i); n++; c+=ok; ll+=-log(ok?p:1-p); m.learnFrom(i,ok);} }
      printf("%d %d %d %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",d,(int)it.size(),c,n?ll/n:0.0,m.wt[0],m.wt[1],m.wt[2],m.wt[3],m.wt[4],m.wt[5]);
    }
  }
  // convergence over the 300 pretraining learners
  printf("CONV\n");
  for(int s=0;s<300;s++){
    LexiMind m(5000+s,w,0.05); int n=0,c=0; double ll=0;
    for(int d=1;d<=30;d++){ m.day=d; vector<int> it=m.plan(8);
      for(size_t q=0;q<it.size();q++){int i=it[q];
        if(!m.W[i].taught) m.teach(i);
        else{ double p=m.predict(i); bool ok=m.simAnswer(i); n++; c+=ok; ll+=-log(ok?p:1-p); m.learnFrom(i,ok);} } }
    for(int k=0;k<6;k++) w[k]=m.wt[k];
    if(s==0||s==9||s==49||s==99||s==199||s==299) printf("%d %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",s+1,ll/n,(double)c/n,w[0],w[1],w[2],w[3],w[4],w[5]);
  }
}
