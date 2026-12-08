# EC Racing

### **Take-home Assignment Disclaimer**
* Author Name:Sean Brainard (LTU ID:000792986)
* Work Ownership: This work is my own. It is not a copy from someone (Yes/No):Yes 
* GenAI Assistance: Percentage of code generated with AI tools: 75% (Used to generate simulation enviroment help with code and testing.)
* Understanding: I understand every part of this code (Yes/No): Yes 
* Confidence: I am confident that I can modify, adapt, and extend this code on my own (Yes/No):Yes

EC Racing is my term project for MCS 5993 at Lawrence Technological University. It asks whether very small neural
networks, of a few hundred to a few thousand parameters, can learn to race Formula 1 circuits they have never seen, and
how imitation learning and neuroevolution behave inside one shared training process.

The full write-up, with every figure and table, is the project report:
[Evolution Racing: Neuroevolution and Imitation Learning for Held-Out Circuits](docs/ec-racing-report.pdf).

## The simulator

The cars race in a top-down 2D simulator that runs at 20 Hz. Each car is a point mass with the top speed of a Formula 1
car (378 km/h) and a grip limit that rises with speed from 5 g to 10 g, two to three times the grip of a real one. There
is no engine power limit, drag or tire model, and a car crashes when its center leaves the road.

Every controller is a small classifier. It reads 18 inputs: nine distance rays to the road edge, its speed, its position
across the road, the road's width, and its offset, heading and the curvature ahead along a precomputed racing line. It
scores 45 actions (nine steering levels times five throttle levels, from full brake to full gas), and the car takes the
highest-scoring one.

Training climbs four levels:

| Level | Tracks |
|---|---|
| Easy | Generated loops |
| Medium | Generated circuits with straights and arcs |
| Hard | Generated circuits with hairpins, chicanes and esses |
| Extra hard | 19 real Formula 1 circuits, driven in both directions |

Twenty harder generated maps are used only to choose each run's final controller. The test is four real circuits that
no car drives in training: Melbourne, Sakhir, Sepang and Silverstone.

## The eight methods

- **Imitation learning:** a hand-designed baseline network and three networks whose architecture Keras Tuner picks by
  random search, Hyperband or Bayesian optimization. All four learn from a scripted expert driver, are corrected by
  DAgger while they drive, and then enter the speed push.
- **Neuroevolution:** an evolution strategy (ES) that evolves the weights of a fixed network, a seeded ES that starts
  from the DAgger-trained baseline, a genetic algorithm (GA) that also grows and shrinks its networks, and NEAT, which
  evolves the network's wiring. These learn only from how well they drive, starting on Easy.

A population moves up a level when at least 90% of it finishes three laps within the target time on every map of a
generation, three generations in a row. The same rule on Extra hard is the mastery goal, after which the speed push
cuts the target time by 2% each time the faster half of the population meets it three generations in a row, until
1,000 generations pass without a new cut. Every evolved car also evolves its own setup beside its network: the length
of its distance sensors and its steering sensitivity.

Each method was trained four times, giving 32 final controllers.

## Results

The 32 final controllers finished 109 of 128 three-lap races on the four unseen circuits, and 20 of them finished all
four circuits, including every GA and every NEAT controller.

| Method | Network found by | Final network | Parameters | Test races finished |
|---|---|---|---|---|
| Baseline | Hand design | 18–16–45 | 1,069 | 12 of 16 |
| KT Random | Random search | 18–16–45 | 1,069 | 15 of 16 |
| KT Hyperband | Hyperband | 18–64–32–45 | 4,781 | 15 of 16 |
| KT Bayesian | Bayesian optimization | 18–64–45 | 4,141 | 12 of 16 |
| ES | Weights, from random | 18–16–45 | 1,069 | 9 of 16 |
| GA | Structure and weights | 18–45 (three runs), 18–17–45 | 855–1,133 | 16 of 16 |
| Seeded ES | From the DAgger baseline | 18–16–45 | 1,069 | 14 of 16 |
| NEAT | Topology and weights | 7–18 hidden nodes | 720–824 | 16 of 16 |

With four runs per method, one failed controller moves a method's total by four races, so the table describes each
method rather than ranking them.

- The fastest flying lap per method and circuit ranges from 1:06.7 to 1:20.5.
- Starting the ES from a trained network shortened the climb to the mastery goal from 1,621–1,843 generations to
  151–329. No NEAT run reached it before training ended.
- Within imitation, DAgger was the decisive step, lifting the networks from 36 to 59 finishes out of 64.
- Three of the four GA runs ended with no hidden layer at all, smaller than the hand-designed baseline.
- Only one controller finished all 20 validation maps, so reliable finishing on new tracks is the main open problem.

## The viewer

A browser application shows training live, with up to 2,000 cars on screen, and races the final controllers on the
test circuits in 3D beside a reference car that laps the racing line in the circuit's pole time. A network window shows
the followed car's network as it drives. Everything runs locally.

## Repository

- [racing](racing): the simulator (numpy, plus a compiled C++ version with identical results), the training methods,
  the evaluation and the viewer
- [notebooks](notebooks): the eight notebooks of the experiment, from the expert dataset to the final evaluation
- [scripts](scripts): runs the notebooks in order, also across several machines
- [tests](tests): about 1,060 automated tests
- [docs](docs): the report, as PDF and Word

Setup and running are covered in Appendix C of the report.

The real circuit layouts come from the [TUM racetrack database](https://github.com/TUMFTM/racetrack-database)
(LGPL-3.0), vendored in [data/racetracks](data/racetracks).
