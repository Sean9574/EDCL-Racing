# EC Racing

### **Take-home Assignment Disclaimer**
* Author Name:Sean Brainard (LTU ID:000792986)
* Work Ownership: This work is my own. It is not a copy from someone (Yes/No):Yes 
* GenAI Assistance: Percentage of code generated with AI tools: 75%% (Used to generate simulation enviroment help with code and testing.)
* Understanding: I understand every part of this code (Yes/No): Yes 
* Confidence: I am confident that I can modify, adapt, and extend this code on my own (Yes/No):Yes

EC Racing is my term project for MCS 5993 at Lawrence Technological University. It asks whether very small neural
networks, a few hundred to a few thousand parameters, can learn to race Formula 1 circuits they have never seen.

Eight training methods race in a top-down 2D simulator:

- **Imitation learning:** a hand-designed network and three Keras Tuner searches (random search, Hyperband, Bayesian
  optimization) learn from a scripted expert driver, are corrected by DAgger while they drive, and are then pushed for
  speed by an evolution strategy.
- **Neuroevolution:** a genetic algorithm that grows its own networks, an evolution strategy on a fixed network, and
  NEAT.
- **Hybrid:** an evolution strategy seeded from the DAgger-trained network.

Each network reads nine distance sensors, its speed, its position on the road and a racing line, and picks one of 45
steering-and-throttle actions. Training climbs from generated loops to 19 real circuits, then keeps tightening a target
lap time. Each method was trained four times, and the 32 drivers were tested on four held-out circuits (Melbourne,
Sakhir, Sepang, Silverstone): they finished 109 of 128 three-lap races, and 20 finished all four circuits.

The full write-up is [docs/ec-racing-report.pdf](docs/ec-racing-report.pdf).

```bash
conda create -y -n ec-racing python=3.13 && conda activate ec-racing
pip install -r requirements.txt
python scripts/run_notebooks.py     # runs the experiment (notebooks 01-08); takes days
python -m racing.app                # race viewer in the browser
```

Real circuit layouts come from the [TUM racetrack database](https://github.com/TUMFTM/racetrack-database)
(LGPL-3.0), vendored in `data/racetracks/`.
