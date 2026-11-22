```
     CCCCC M   M CCCCC  AAA  TTTTT                                            @@@@@@@@@@@@@
     C     MM MM C     A   A   T                                        @@@@@             @@@@@@@@@@@@@
     C     M M M C     AAAAA   T                               @@@@@@@@                               @@@@@@@
     CCCCC M   M CCCCC A   A   T                             @@@                                             @@
     -----------------------------                        @@                                                   @@
     local llm, from scratch, in C                    @@@                                                        @@
                                                    @@                                                             @@
     That's right! It's an LLM                   @@@                                      @@                         @@
     written completely from                 @@@                                          @@                           @@
     scratch by an amateur 13           @@@@                                              @@                             @
     year old!                       @@                                                   @@                              @
                                 @@@                                                       @                               @
                               @@                                                          @                                @@
      __                     @@                            @@                              @                    @            @@
      ||                   @@                     @       @@                               @          @                       @
      ||               @@@                      @@@@     @@                                @         @                        @
      ||  @@@@@@@@@  @@                @@@@@@@@@ @@      @                                @@        @                  @      @
      ||   @@                                   @@      @                                 @@       @@                  @@    @@
      ||    @@       @@@        @ @@ @@@      @@       @@                                 @       @@                   @@    @@
      ||      @         @@@@@ @@@@@@          @       @@                                  @      @                     @@    @@
      ||       @                             @@       @                                  @      @                      @     @@
      ||       @@                              @     @@          @@                            @                       @     @@
      ||        @                              @@    @           @@                           @            @@         @@      @
      ||       @@                    @         @@   @@            @                         @@            @@          @       @
      ||      @@        @ @@      @@@  @        @   @              @@                      @@           @@           @       @@
      ||      @        @@  @@     @@ @@@        @  @@                @@                   @@          @@            @        @
   \------/   @@         @                      @                      @@                @           @@            @         @
    \    /      @@           @ @@@            @@                         @@@       @@@@@@                          @         @@
     \  /        @@        @     @          @@                             @@   @@     @@                         @           @
      \/           @@        @@       @@@  @                                  @ @       @@                        @           @
                    @ @@@@   @@@@@   @@    @@@@@@@@@@@@                         @@        @                        @           @
                  @@ @@ @@@@      @@   @@                                       @@        @@                       @@          @@
                 @@  @  @    @@  @@      @@                                     @          @             @@@        @           @
      __            @   @      @@@         @@@                                 @           @          @@@           @@          @@
      ||            @   @          @@                                          @            @                        @           @
      ||              @@             @@@                                       @             @@                       @          @
      ||                                @@               @@@ @@                @              @@                      @          @
      ||                                @@             @@    @@               @                 @@                    @         @@
      ||                                  @           @@       @@              @                  @                   @@       @@
      ||                                  @@         @@         @              @                @@                    @      @@@
      ||                                   @         @          @@            @@             @@@                      @@@@@@
      ||                                   @@        @           @            @           @@@          @@@@@          @
      ||                                    @        @           @@          @@          @@          @@    @          @
      ||                                    @       @@            @          @             @@@@@@@@@@     @@         @@
      ||                                   @@      @@              @        @                             @          @
      ||                                   @@      @               @       @                              @         @@
   \------/                                @@     @               @       @                              @@        @@
    \    /                                 @@    @              @@      @@                               @         @
     \  /                              @@@@@   @@            @@        @@                               @         @
      \/                             @@        @@            @@       @@                                @         @
                                   @@       @@                @@@@@@@                                 @       @@@
                                    @@@@@@@                                                            @@@@@@@
```

Excuse the ASCII art. Now:

# BIG DISCLAIMER THAT YOU NEED TO READ RIGHT NOW (VERY SUPER IMPORTANT)!!!!!

This is not vibecoded. When i'm on reddit looking at whatever new software is made, 99% of it is "I made this, super duper fast tool, in rust" and then i look inside and the only contributor is claude. I don't want to say no AI was used at all but no agent wrote things for me. All code goes through me and i write most of it. 

## For starters

### Name

I named the project cmcat because i recently saw the Wikipedia article for the Chinese Mountain Cat and thought it looked cute.

https://en.wikipedia.org/wiki/Chinese_mountain_cat

### What's inside

This project **DOES NOT** have:
- Any python
- Any internet connections
- Any telemetry
- The need for 1200$ in GPUs to run a decent 7b model at okay speeds
- Big corporation behind the project
- Hardware optimizations (AVX or whatever it's called, Accelerate, OpenBLAS, that's all in progress)

This project has:
- 75kb of linear algebra (cmai.c), tokenizer and model i/o (misc.c) and 2 programs for running and training
- QK-norm, RoPE, GQA, SwiGLU, Muon, ADOPT, BitNet style ternary weights, KV cache, long story short, its efficient and has modern math
- Soul (no Claude Code agent 200$/month subscription generated code here)

## Main course

### Building & Usage

Why the fuck would you even consider building this?

To build, you need OpenMP, GCC and Make. Using make:

`make run` `make train` `make all`

No make? No problem:

`gcc run.c -o run -lm -O3 -march=native -fopenmp -Wall -Wextra` `gcc train.c -o train -lm -O3 -march=native -fopenmp -Wall -Wextra`

No OpenMP? No Make? Not my problem.

The 2 programs (run and train) have no CLI. Everything's hardcoded. For now. I'm going to add it later (see "What's next for cmcat?"). Just make all and run the 2 executeables that come out.

### Status

This is a toy scale model. What this code trains right now is a 600k (not m, not b, k) parameter model on TinyStories (by Eldan & Li, Microsoft Research). This is not a cohesive model. It doesn't have hardware optimizations, it doesnt have a normal file format for the models.

Also, this is a ghost project. I'm writing all this code but literally no one knows about it. I'm not advertising a project that is still very work in progress and i could abandon at any time! If you found this repo before i tell anyone about it, leave an issue, also, how would you even find this?

### Why?

Big companies suck, and with the AI boom they suck even more. Let me give you some examples:

Google used to be a simple search engine. No ads, no weather, just results. Now their search engine is bloated, they have their borderline spyware on 99% of all android phones and they're shoving AI down our throats. In 2025, Google ended its pledge not to use AI for weapons and surveillance.

OpenAI used to be a cool nonprofit startup. They were innovating and scaling machine learning until ChatGPT. Now they buy and sell your data, make their models super flattering to hook users and make them rely on their models emotionally, not as a tool but as a companion. On January 10, 2024, its "usage policies" removed the ban on "activity that has high risk of physical harm", aka war and weapons and surveillance. Oh, and did i mention they're the reason why the RAM in my computer now costs more than my entire computer when i bought the parts in 2021? It's 16gb of ddr4 server ram, not even fancy RGB RAM. Even their CEO says that from a "global allocation perspective" it would be better to put all RAM in their data centers.

Now, i don't have anything against LLMs as a technology. I'd say AI is actually pretty cool. Your computer can now talk and code and help brainstorm and do boring stuff for you. Great. What's not cool is how it's being used. It's not cool how companies are putting it everywhere and how their whole thing of scaling by just getting more hardware, not by innovating and finding ways to use less resources has made all electronics even less accessible to the average person. It's not cool how companies are making AI a companion instead of a tool. They're making the clankers pretend they're your mother.

Local LLMs are awesome. I like how it is possible to use AI without depending on companies. However, local LLMs (and just LLMs in general) aren't as efficient as they can be. Ternary models are cool and they make it possible to run models fast on a 20$ Xeon. Is your average local LLM ternary? No. Everyone forgot about BitNet 2 weeks after it got published.

So that's where cmcat comes in. I'm making models that run on your laptop and don't complain. Unless you have a netbook from 2012, i'm talking about more or less modern laptops that aren't e-waste.

P.S. go check the claims i made about OpenAI and Google. do not forget to fact check. do not believe me at first glance.

## For dessert (and legality)

### What's next for cmcat?

Right now i'm finishing up the complicated math part of things. Then i am going to add hardware optimizations such as OpenBLAS, then i'm polishing everything up so it feels like a real tool and then i'm gonna tell Reddit or whatever. Then i'll probably do a fundraiser or a kickstarter or plain donations, rent a server and train like 5 models.

### Goal

Coherent, smart local LLM i can run on my phone with actually good context length.

### Contributing

Please contribute. Contact me (preferably using the issues tab, remind me to change this to "preferably email" when i get the money for a vps and a domain name so i can stop using gmail) if you want to implement a relatively big change, be honest about AI usage, comment your code and make it readable. Why am i even writing this? No one will contribute. Do whatever the hell you want

### Legal

#### License

AGPL v3 (changed from GPL v3 in October of 2026)

### Usage legality

Comply with the license. If not, i will sue. Don't worry, the money will be put to good use. Try me.

### Why is there no web ui? Where's the python wrapper?

cmcat is and will be an engine. It will be a hammer, not a toolbox. It will not be a whole suite. It will run and train only one type of model: cmcat. Maybe others if they use similar architecture, might do some porting, not a problem for now.

And look at this (THIS IS NOT HOW IT WORKS RIGHT NOW! THIS IS A GOAL! THIS IS WHAT I AM AIMING FOR!): `cat document.txt | ./run model.bin --prompt "Summarize this:" > summary.txt` What a beauty! When i reach the "polish everything up" stage, this is what will happen. stdin, stdout. Making wrappers is not my job. Do it yourself, i'm making it easy.
