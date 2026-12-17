// ============================================================================
//  LexiMind - AI Vocabulary Learning System  (single file, C++11, no input needed)
//  Student : NETHRA R   |   Reg. No. : 711526BCS172   |   CSE - E, KKIT
//
//  Run in any online C++ compiler (OnlineGDB, Programiz, JDoodle, ...).
//  The recall model is PRETRAINED: its weights (PRETRAINED_W) were learned
//  offline from 300 simulated learners x 30 days (see pretrain() at the end,
//  enabled only with -DTRAIN) and are stored inside this file.
// ============================================================================
#include <iostream>
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <random>
using namespace std;

// ---- PRETRAINED recall-model weights: bias, accuracy, retention, level, length, lapses
static const double PRETRAINED_W[6] = { -1.6521, 0.6031, 3.3342, 1.0776, -0.0443, -1.0321 };

struct Word {
    string text, pos, meaning, example;
    int level;                 // 1 (easy) .. 5 (hard)
    bool taught;               // has the word been introduced?
    double stability;          // memory strength S in days
    int lastDay, reps, lapses, seen, correct;
};

static Word mk(const char* t, const char* p, const char* m, const char* e, int l) {
    Word w; w.text = t; w.pos = p; w.meaning = m; w.example = e; w.level = l;
    w.taught = false; w.stability = 1.0; w.lastDay = 0; w.reps = 0; w.lapses = 0; w.seen = 0; w.correct = 0;
    return w;
}

static vector<Word> wordBank() {
    vector<Word> b;
    b.push_back(mk("scarce","adjective","not enough; rare","Fresh water is scarce in the desert.",1));
    b.push_back(mk("hinder","verb","to make something difficult to do","Heavy rain may hinder the rescue work.",1));
    b.push_back(mk("diligent","adjective","working hard and carefully","A diligent student revises every day.",1));
    b.push_back(mk("conserve","verb","to save and protect from waste","We should conserve water and electricity.",1));
    b.push_back(mk("vivid","adjective","bright, clear and full of life","She gave a vivid description of the festival.",1));
    b.push_back(mk("obstacle","noun","something that blocks the way","Fear is the biggest obstacle to success.",1));
    b.push_back(mk("modest","adjective","not showy; humble","He is modest about his achievements.",1));
    b.push_back(mk("gather","verb","to bring or come together","Students gather in the hall at nine.",1));
    b.push_back(mk("abundant","adjective","existing in large quantity","Rice is abundant in the delta region.",2));
    b.push_back(mk("reluctant","adjective","unwilling and hesitant","He was reluctant to speak in public.",2));
    b.push_back(mk("fragile","adjective","easily broken or damaged","Handle the fragile glass with care.",2));
    b.push_back(mk("inspire","verb","to fill with the urge to do something good","Good teachers inspire their students.",2));
    b.push_back(mk("summit","noun","the highest point","They reached the summit at dawn.",2));
    b.push_back(mk("reliable","adjective","able to be trusted","She is a reliable friend.",2));
    b.push_back(mk("enhance","verb","to improve the quality of","Practice will enhance your skills.",2));
    b.push_back(mk("benefit","noun","an advantage or gain","Exercise has many health benefits.",2));
    b.push_back(mk("meticulous","adjective","very careful about details","A meticulous editor checks every comma.",3));
    b.push_back(mk("eloquent","adjective","fluent and persuasive in speaking","The principal gave an eloquent speech.",3));
    b.push_back(mk("mitigate","verb","to make less severe","Trees mitigate the effect of heat.",3));
    b.push_back(mk("ambiguous","adjective","having more than one possible meaning","The ambiguous answer confused everyone.",3));
    b.push_back(mk("resilience","noun","ability to recover quickly","Her resilience helped her after failure.",3));
    b.push_back(mk("prudent","adjective","careful and sensible about the future","It is prudent to save some money.",3));
    b.push_back(mk("contemplate","verb","to think about deeply","He contemplated changing his career.",3));
    b.push_back(mk("anomaly","noun","something unusual or irregular","The data had one clear anomaly.",3));
    b.push_back(mk("ephemeral","adjective","lasting a very short time","Fame can be ephemeral.",4));
    b.push_back(mk("pragmatic","adjective","dealing with things in a practical way","She took a pragmatic approach to the problem.",4));
    b.push_back(mk("substantiate","verb","to support a claim with evidence","Please substantiate your claim with data.",4));
    b.push_back(mk("ubiquitous","adjective","found everywhere","Smartphones are ubiquitous today.",4));
    b.push_back(mk("scrutinize","verb","to examine very closely","Auditors scrutinize every transaction.",4));
    b.push_back(mk("dilemma","noun","a difficult choice between two options","He faced a dilemma between two job offers.",4));
    b.push_back(mk("candid","adjective","honest and direct","I appreciate your candid feedback.",4));
    b.push_back(mk("aggregate","noun","a total formed by combining parts","The aggregate score decided the winner.",4));
    b.push_back(mk("ostentatious","adjective","showy in order to impress","The ostentatious car attracted attention.",5));
    b.push_back(mk("obfuscate","verb","to make unclear or confusing","Jargon can obfuscate the real message.",5));
    b.push_back(mk("magnanimous","adjective","generous and forgiving","He was magnanimous in victory.",5));
    b.push_back(mk("ameliorate","verb","to make something bad better","New policies ameliorate living conditions.",5));
    b.push_back(mk("perfunctory","adjective","done quickly without real care","He gave the report a perfunctory glance.",5));
    b.push_back(mk("equanimity","noun","calmness under pressure","She faced the crisis with equanimity.",5));
    b.push_back(mk("capricious","adjective","changing mood or behaviour suddenly","The weather here is capricious.",5));
    b.push_back(mk("juxtapose","verb","to place side by side to compare","The exhibit juxtaposes old and new art.",5));
    return b;
}

class LexiMind {
public:
    vector<Word> W;
    double wt[6];                 // weights of the recall predictor
    double lr;                    // learning rate of online training
    int day;
    vector<double> trueS;         // hidden memory strength of the simulated learner
    vector<int> trueLast;
    mt19937 rng;

    LexiMind(unsigned seed, const double* w0, double rate) : rng(seed) {
        W = wordBank(); day = 1; lr = rate;
        for (int k = 0; k < 6; k++) wt[k] = w0[k];
        for (size_t i = 0; i < W.size(); i++) {
            trueS.push_back(2.0 + 0.8 * (W[i].level - 1));   // 2.0 .. 5.2 days
            trueLast.push_back(0);
        }
    }
    double rnd() { return (rng() >> 8) / 16777216.0; }

    // ---------- feature vector x = (1, a, R, L/5, n/12, m/5) ----------
    void features(int i, double* x) const {
        const Word& w = W[i];
        x[0] = 1.0;
        x[1] = (w.correct + 1.0) / (w.seen + 2.0);        // Laplace-smoothed accuracy
        x[2] = retention(i);
        x[3] = w.level / 5.0;
        x[4] = w.text.size() / 12.0;
        x[5] = min(w.lapses, 5) / 5.0;
    }
    // ---------- Ebbinghaus forgetting curve  R = exp(-t / S) ----------
    double retention(int i) const {
        if (!W[i].taught) return 0.0;
        int t = max(0, day - W[i].lastDay);
        return exp(-t / W[i].stability);
    }
    // ---------- AI model 1 : logistic regression  P(recall) ----------
    double predict(int i) const {
        double x[6], z = 0;
        features(i, x);
        for (int k = 0; k < 6; k++) z += wt[k] * x[k];
        return 1.0 / (1.0 + exp(-z));
    }
    // online learning after every answer (1 step of gradient descent) + memory update
    void learnFrom(int i, bool ok) {
        double x[6], p = predict(i), y = ok ? 1.0 : 0.0;
        features(i, x);
        for (int k = 0; k < 6; k++) wt[k] += lr * (y - p) * x[k];
        Word& w = W[i];
        double R = retention(i);
        w.seen++; w.reps++;
        if (ok) { w.correct++; w.stability = min(60.0, w.stability * (1.3 + 1.5 * (1.0 - R))); }
        else    { w.lapses++;  w.stability = max(0.5, w.stability * 0.5); }
        w.lastDay = day;
    }
    void teach(int i) {                      // introduce a new word
        W[i].taught = true; W[i].stability = 1.0; W[i].lastDay = day;
        trueLast[i] = day;
    }
    // ---------- AI model 2 : adaptive session planner ----------
    vector<int> plan(int n) const {
        vector<pair<double,int> > due;
        double sum = 0; int cnt = 0, mastered = 0;
        for (size_t i = 0; i < W.size(); i++) if (W[i].taught) {
            double p = predict(i);
            sum += p; cnt++;
            if (W[i].stability >= 7) mastered++;
            if (p < 0.85) due.push_back(make_pair(p, (int)i));
        }
        sort(due.begin(), due.end());                       // weakest memory first
        vector<int> out;
        for (size_t k = 0; k < due.size() && (int)out.size() < n; k++) out.push_back(due[k].second);
        double avg = cnt ? sum / cnt : 1.0;
        int slots = n - (int)out.size();
        int maxNew = slots <= 0 ? 0 : (avg > 0.70 ? slots : max(1, slots / 2));
        int ceilLevel = 2 + mastered / 4;                   // difficulty grows with mastery
        for (int lv = 1; lv <= 5 && lv <= ceilLevel; lv++)
            for (size_t i = 0; i < W.size(); i++)
                if (!W[i].taught && W[i].level == lv && maxNew > 0) { out.push_back((int)i); maxNew--; }
        return out;
    }
    // ---------- AI model 3 : confusable wrong options ----------
    static int editDist(const string& a, const string& b) {
        vector<vector<int> > d(a.size() + 1, vector<int>(b.size() + 1));
        for (size_t i = 0; i <= a.size(); i++) d[i][0] = (int)i;
        for (size_t j = 0; j <= b.size(); j++) d[0][j] = (int)j;
        for (size_t i = 1; i <= a.size(); i++)
            for (size_t j = 1; j <= b.size(); j++)
                d[i][j] = min(min(d[i-1][j] + 1, d[i][j-1] + 1), d[i-1][j-1] + (a[i-1] != b[j-1]));
        return d[a.size()][b.size()];
    }
    vector<int> distractors(int i, int k) {
        vector<pair<double,int> > sc;
        for (size_t j = 0; j < W.size(); j++) if ((int)j != i) {
            double s = (W[j].pos == W[i].pos) ? 2.0 : 0.0;
            s += 1.0 - abs(W[j].level - W[i].level) / 4.0;
            s += 1.0 - editDist(W[i].text, W[j].text) / (double)max(W[i].text.size(), W[j].text.size());
            s += rnd() * 0.3;
            sc.push_back(make_pair(-s, (int)j));
        }
        sort(sc.begin(), sc.end());
        vector<int> out;
        for (int m = 0; m < k; m++) out.push_back(sc[m].second);
        return out;
    }
    // ---------- suffix-aware hint engine ----------
    string hint(const string& w) const {
        static const char* suf[][2] = {
            {"ous","-ous = full of / having the quality of"}, {"ent","-ent = state or quality of"},
            {"ate","-ate = to make or to do"}, {"ize","-ize = to make or to become"},
            {"ity","-ity = state or quality of"}, {"ive","-ive = tending to"},
            {"ble","-ble = able to be"}, {"ant","-ant = state or quality of"} };
        for (int s = 0; s < 8; s++) {
            string e = suf[s][0];
            if (w.size() > e.size() + 2 && w.compare(w.size() - e.size(), e.size(), e) == 0) return suf[s][1];
        }
        return "no common suffix - learn the whole word as one unit";
    }
    // ---------- simulated learner (hidden memory) ----------
    double trueRecall(int i) const {
        if (!W[i].taught) return 0.0;
        return exp(-(double)(day - trueLast[i]) / trueS[i]);
    }
    bool simAnswer(int i) {
        bool ok = rnd() < trueRecall(i);
        trueS[i] = ok ? min(60.0, trueS[i] * 1.5) : max(0.5, trueS[i] * 0.6);
        trueLast[i] = day;
        return ok;
    }
    // ---------- statistics ----------
    void counts(int& nw, int& lr_, int& st) const {
        nw = lr_ = st = 0;
        for (size_t i = 0; i < W.size(); i++) {
            if (!W[i].taught) nw++; else if (W[i].stability >= 7) st++; else lr_++;
        }
    }
    void avgTrue(double& all, double& learned) const {
        double s = 0; int n = 0;
        for (size_t i = 0; i < W.size(); i++) { s += trueRecall((int)i); if (W[i].taught) n++; }
        all = s / W.size(); learned = n ? s / n : 0.0;
    }
};

// ============================================================================
//  Presentation helpers
// ============================================================================
static void line(char c, int n) { for (int i = 0; i < n; i++) putchar(c); putchar('\n'); }

static void showWeights(const double* w) {
    const char* nm[6] = {"bias","past accuracy","retention","word level","word length","lapses"};
    for (int k = 0; k < 6; k++) printf("    %-14s %+8.3f\n", nm[k], w[k]);
}

static void runSession(LexiMind& m, int n) {
    vector<int> items = m.plan(n);
    printf("\n=== Learning session (day %d) : %d items ===\n", m.day, (int)items.size());
    int score = 0, asked = 0;
    for (size_t q = 0; q < items.size(); q++) {
        int i = items[q];
        Word& w = m.W[i];
        if (!w.taught) {
            m.teach(i);
            printf("\n  [NEW WORD] %s (%s), level %d\n    meaning : %s\n    example : %s\n    hint    : %s\n",
                   w.text.c_str(), w.pos.c_str(), w.level, w.meaning.c_str(), w.example.c_str(), m.hint(w.text).c_str());
            continue;
        }
        double p = m.predict(i);
        bool ok = m.simAnswer(i);
        asked++;
        if (p < 0.5) {                                               // multiple choice
            printf("\n  [Predicted recall %.0f%%] Multiple choice\n  What does \"%s\" (%s) mean?\n", p*100, w.text.c_str(), w.pos.c_str());
            vector<int> d = m.distractors(i, 3), opt(d);
            opt.push_back(i);
            for (int k = 3; k > 0; k--) swap(opt[k], opt[m.rng() % (k + 1)]);
            int right = 0; for (int k = 0; k < 4; k++) if (opt[k] == i) right = k;
            int pick = right;
            if (!ok) { do pick = m.rng() % 4; while (pick == right); }
            for (int k = 0; k < 4; k++) printf("    %c) %s\n", 'A' + k, m.W[opt[k]].meaning.c_str());
            printf("  Your answer (A-D): %c\n", 'A' + pick);
        } else if (p < 0.8) {                                        // fill in the blank
            printf("\n  [Predicted recall %.0f%%] Fill in the blank\n  Word starting with '%c' (%s): %s\n    pattern: %c", p*100, w.text[0], w.pos.c_str(), w.meaning.c_str(), w.text[0]);
            for (size_t k = 1; k < w.text.size(); k++) printf(" _");
            string a = w.text; if (!ok) swap(a[a.size()-1], a[a.size()-2]);
            printf("\n  Your answer: %s\n", a.c_str());
        } else {                                                     // active recall
            printf("\n  [Predicted recall %.0f%%] Active recall (type the word)\n  Meaning: %s\n", p*100, w.meaning.c_str());
            string a = w.text; if (!ok) swap(a[a.size()-1], a[a.size()-2]);
            printf("  Your answer: %s\n", a.c_str());
        }
        m.learnFrom(i, ok);
        if (ok) { score++; printf("  Correct!\n"); }
        else printf("  Not quite - answer: %s. %s\n", w.text.c_str(), w.example.c_str());
        printf("  Memory strength: %.1f days\n", w.stability);
    }
    printf("\n  Session score: %d/%d\n", score, asked);
}

static void dashboard(const LexiMind& m) {
    int nw, lr_, st; m.counts(nw, lr_, st);
    printf("\n--- Progress dashboard (day %d) ---\n  Total words: %d | New: %d | Learning: %d | Strong: %d\n", m.day, (int)m.W.size(), nw, lr_, st);
    vector<pair<double,int> > r;
    for (size_t i = 0; i < m.W.size(); i++) if (m.W[i].taught) r.push_back(make_pair(m.predict((int)i), (int)i));
    sort(r.begin(), r.end());
    printf("  Words at risk of being forgotten (predicted recall):\n");
    for (size_t k = 0; k < r.size() && k < 5; k++)
        printf("    %-12s %3.0f%%\n", m.W[r[k].second].text.c_str(), r[k].first * 100);
}

// ---------- benchmark: 0 = fixed flashcards, 1 = LexiMind pretrained, 2 = LexiMind untrained ----------
static void bench(int mode, int learners, double all[6], double learned[6]) {
    static const double ZERO[6] = {0,0,0,0,0,0};
    for (int c = 0; c < 6; c++) all[c] = learned[c] = 0;
    for (int s = 0; s < learners; s++) {
        LexiMind m(1000 + s, mode == 1 ? PRETRAINED_W : ZERO, 0.02);
        for (int d = 1; d <= 60; d++) {
            m.day = d;
            if (mode == 0) {
                for (int k = 0; k < 8; k++) {
                    int i = (8 * (d - 1) + k) % 40;
                    if (!m.W[i].taught) m.teach(i); else m.simAnswer(i);
                }
            } else {
                vector<int> it = m.plan(8);
                for (size_t q = 0; q < it.size(); q++) {
                    int i = it[q];
                    if (!m.W[i].taught) m.teach(i); else { bool ok = m.simAnswer(i); m.learnFrom(i, ok); }
                }
            }
            if (d % 10 == 0) { double a, l; m.avgTrue(a, l); all[d/10-1] += a / learners; learned[d/10-1] += l / learners; }
        }
    }
}

#ifdef TRAIN
// ---------- offline pretraining (not used when the program is submitted) ----------
static void pretrain() {
    double w[6] = {0,0,0,0,0,0};
    for (int s = 0; s < 300; s++) {
        LexiMind m(5000 + s, w, 0.05);
        for (int d = 1; d <= 30; d++) {
            m.day = d;
            vector<int> it = m.plan(8);
            for (size_t q = 0; q < it.size(); q++) {
                int i = it[q];
                if (!m.W[i].taught) m.teach(i); else { bool ok = m.simAnswer(i); m.learnFrom(i, ok); }
            }
        }
        for (int k = 0; k < 6; k++) w[k] = m.wt[k];
    }
    printf("{ %.4f, %.4f, %.4f, %.4f, %.4f, %.4f }\n", w[0], w[1], w[2], w[3], w[4], w[5]);
}
int main() { pretrain(); return 0; }
#else
int main() {
    line('=', 60);
    printf("   LexiMind - AI Vocabulary Learning System (pretrained model)\n");
    line('=', 60);
    printf("\n[1] Pretrained recall-model weights loaded:\n");
    showWeights(PRETRAINED_W);

    LexiMind m(2026, PRETRAINED_W, 0.02);
    printf("\n[2] Automatic demonstration (simulated learner, 10 items per day)\n");
    for (int d = 1; d <= 4; d++) {
        m.day = d;
        printf("\n"); line('-', 15); printf(" DEMO DAY %d\n", d); line('-', 15);
        runSession(m, 10);
        if (d == 1 || d == 4) dashboard(m);
    }
    printf("\n[3] Model weights after online learning (fine-tuned during the demo):\n");
    showWeights(m.wt);

    printf("\n[4] Benchmark: 30 simulated learners x 60 days, 8 items per day\n");
    double fa[6], fl[6], pa[6], pl[6], ua[6], ul[6];
    bench(0, 30, fa, fl); bench(1, 30, pa, pl); bench(2, 30, ua, ul);
    printf("\n  Average recall probability over all 40 words\n");
    printf("  Day | Fixed flashcards | LexiMind (untrained) | LexiMind (pretrained)\n");
    printf("  ----+------------------+----------------------+----------------------\n");
    for (int c = 0; c < 6; c++)
        printf("  %3d |      %5.1f%%      |        %5.1f%%        |        %5.1f%%\n", (c+1)*10, fa[c]*100, ua[c]*100, pa[c]*100);
    printf("\n  Day 60, learned words only: fixed %.1f%% | untrained %.1f%% | pretrained %.1f%%\n", fl[5]*100, ul[5]*100, pl[5]*100);
    printf("  (Simulation results - not a trial with human learners.)\n");
    return 0;
}
#endif
