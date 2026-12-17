# LexiMind – AI Vocabulary Learning System

Mini project (Computer Science and Engineering, I Year) by **Nethra R**, Kalaignar Karunanidhi Institute of Technology.

LexiMind is an offline vocabulary learner written in C++ (standard library only). It models the memory of every word with the Ebbinghaus forgetting curve, predicts recall with a **pretrained logistic-regression model** that keeps learning online, plans each session (weakest words first), chooses the question type from the predicted recall, and builds confusable wrong options.

## Contents
| Path | What it is |
|---|---|
| `index.html` | Working website prototype (same engine and pretrained weights as the C++ program, running in JavaScript) |
| `src/leximind.cpp` | Complete C++ source (364 lines) |
| `output/leximind_output.txt` | Real output of the program |
| `output/pretraining_log.txt` | Pretraining history: first 10 training days and convergence over 300 learners |
| `tools/pretrain_log.cpp` | Replays the pretraining with logging (`#include`s the main source) |
| `docs/LexiMind_Mini_Project_Report.pdf` | Mini project report |
| `screenshots/` | Console output, training chart, benchmark chart, website screen |

## Run the C++ program
```bash
g++ -std=c++11 src/leximind.cpp -o leximind
./leximind                  # demo + benchmark, no input needed
g++ -std=c++11 -DTRAIN src/leximind.cpp -o train && ./train   # reproduces the pretrained weights
```

## Run the website
Open `index.html` in a browser, or publish it with GitHub Pages: **Settings → Pages → Deploy from branch → main / (root)**.

## Results (simulation, 30 learners, 60 days, average recall over all 40 words)
Fixed flashcards 26.6 % · LexiMind untrained 27.8 % · LexiMind pretrained 40.3 %.
These results come from simulated learners, not from a trial with human learners.
