# Literature table (draft) — Framing 1: robustness of an RL BCI copilot to the user

Drafted by Claude Code on 14 Dec 2026 from Consensus searches (Semantic Scholar / OpenAlex index). **Every entry was found in a search result and its abstract was read; no full text was read.** Before citing, Ruxandra must open each paper, check the bibliographic details (authors, year, venue, pages), and check that what the table says matches the paper. The "Relation to this study" column is a draft for Ruxandra to rewrite in her own words.

Items marked **verify** have a detail in the search record that looks uncertain (year or venue).

## A. Comparison table (for the paper)

| # | Paper | Problem | Method | User / environment | Robustness or generalisation | Memory in the policy | Relation to this study |
|---|---|---|---|---|---|---|---|
| 1 | Lee et al., 2025, *Nature Machine Intelligence* | Improve BCI performance | Hybrid CNN + ReFIT-like Kalman decoder; RL copilots (shared autonomy) for cursor and robotic arm | Non-invasive EEG; healthy users and one participant with paralysis; copilots trained with a simulated user | Not studied for the copilot | Recurrent (LSTM) copilot in code | Source paper. We vary the simulated user the copilot is trained on and test it against noisier users |
| 2 | Reddy et al., 2018, *RSS* | Shared autonomy without knowing the goal, user policy or dynamics | Model-free deep RL, human-in-the-loop; reward only | Video game and real quadrotor; 16 users and synthetic pilots | Agent infers the user's goal from their input | Not stated in abstract | Same idea as Lee's copilot: goal is hidden and inferred from user input |
| 3 | Mülling et al., 2015, *RSS* (**verify**: a journal version may exist) | BCI robot-arm control with noisy, low-dimensional commands | Computer vision, intent inference, arbitration between user and autonomy | Two participants with intracortical BCIs, 7-DoF arm | Assistance level adjustable to task difficulty | Not RL | Earlier BCI shared control, hand-designed rather than learned |
| 4 | Phang et al., 2025, *Ann. N.Y. Acad. Sci.* | Combine EEG control with a deep RL agent | TD3 agent sharing control with EEG-decoded commands | Human EEG, simulated environment | Shifting authority to the agent helped when decoding was poor | Not stated | Another RL copilot for EEG BCI; not about robustness to the user |
| 5 | Gilja et al., 2012, *Nature Neuroscience* | Low BCI performance | ReFIT Kalman filter (closed-loop assumptions) | Rhesus monkeys, intracortical arrays | Generalises to harder tasks without retraining | — | Decoder family Lee builds on |
| 6 | Cunningham et al., 2010, *J. Neurophysiol.* | Offline decoder tuning ignores feedback | Online prosthesis simulator: human in closed loop with synthetic neural activity | Healthy humans; checked in a monkey | Offline and online choices differ | — | Simulated users are useful but can mislead: our results depend on the surrogate user |
| 7 | Willett et al., 2019, *Scientific Reports* | Choose decoder parameters for closed-loop iBCI | User-specific feedback-control model of the BCI user | 3 BrainGate2 participants | Model predicted performance on held-out data | — | A validated user model; ours (Lee's surrogate) is not validated against real users |
| 8 | Shin et al., 2022, *Front. Hum. Neurosci.* | Cheaper BCI parameter testing | Closed-loop simulated motor-imagery EEG | 10 healthy subjects, compared with online runs | Simulated conclusions matched online ones | — | EEG user simulation, close to Lee's non-invasive setting |
| 9 | Tobin et al., 2017, *IROS* | Sim-to-real gap | Domain randomisation of rendering | Robot object localisation and grasping | Real world as "another variation" | — | Origin of domain randomisation (DR) |
| 10 | Peng et al., 2018, *ICRA* | Sim-to-real for control | Randomise simulator dynamics during training | Robot arm pushing | Policies robust to calibration error | Not stated in abstract (check full text) | DR of dynamics; our DR is over the user's noise |
| 11 | Muratore et al., 2022, *Frontiers in Robotics and AI* | — | Review of learning from randomised simulations | Robotics | DR methods and their limits | — | Review to cite for DR background |
| 12 | Chen et al., 2022, *ICLR* | Why DR works | Theory: simulator as a set of MDPs; bounds on the sim-to-real gap | Theoretical | DR can transfer without real data | Shows memory (history-dependent policies) matters under DR | Predicts memory should help under DR; relevant to our memory results (B, D) |
| 13 | Mehta et al., 2019/2020, *CoRL* (**verify** year) | Uniform DR can give suboptimal, high-variance policies | Active DR: learn which environment variations to sample | Simulated physics and a real robot | More robust, consistent policies | — | Alternative explanation for Wide DR doing worse: uniform sampling over a wide range |
| 14 | Siekmann et al., 2020, *RSS* | Memory for sim-to-real biped control | Recurrent policies with dynamics randomisation | Real human-scale bipedal robot | RNNs overfit simulation physics unless trained with DR | RNN memory encodes dynamics parameters (online system identification) | Memory can identify the environment; our copilot's memory may do the same for the user |
| 15 | Ni et al., 2022, *ICML* | Is recurrent model-free RL good for POMDPs? | Careful recurrent model-free RL implementation | 21 POMDP benchmarks | Robust RL and generalisation cast as POMDPs | Recurrent; matches or beats specialised methods on 18/21 | Our task is a POMDP (goal hidden); baseline for why an LSTM copilot is used |
| 16 | Schulman et al., 2017, *arXiv* | Policy gradient stability and simplicity | PPO (clipped surrogate objective) | Robotic locomotion, Atari | — | — | Algorithm used (RecurrentPPO; PPO for feedforward copilots) |
| 17 | Zhang et al., 2021, *ICLR* | Robustness to perturbed observations | Training with learned adversaries (ATLA) | Continuous control | Robust under strong adversaries | LSTM policy found more robust; history helps | Another case where memory supports robustness |
| 18 | Vinitsky et al., 2020, *arXiv* | Robust RL to dynamics changes | Population of adversaries | Robotics benchmarks | Similar robustness to DR, avoids a common DR failure mode | — | Alternative to DR for robustness; future work |
| 19 | Kirk et al., 2023, *JAIR* | Generalisation in deep RL | Survey of zero-shot generalisation | — | Formalism, benchmarks and methods | — | Frame "robustness to a new user" as zero-shot generalisation |

## B. Gap (draft, for Ruxandra to rewrite)

RL copilots for BCIs (1, 2, 4) are trained against a simulated user, and simulated users are known to be imperfect stand-ins (6, 7, 8). In robotics, the standard answer to such mismatch is to train on harder or randomised simulators (9, 10, 11), and theory and robotics work suggest that recurrent memory helps under randomisation (12, 14, 17). No study we found tests whether training a BCI copilot on a noisier or randomised simulated user makes it more robust, or whether its memory matters.

## C. Not included, and why

- Pinto et al. 2017 (robust adversarial RL): not returned by the search; add only after finding and checking it.
- Hausknecht & Stone 2015 (DRQN): not searched; add only after checking it.
- Two 2026 Zenodo notes on choosing DR ranges: not peer-reviewed.

## D. Search log

Consensus, 14 Dec 2026, queries (3 results each): Lee 2025 BCI copilot; shared autonomy via deep RL; domain randomisation sim-to-real; dynamics randomisation and recurrent policy; recurrent model-free RL for POMDPs; PPO; ReFIT Kalman filter; simulated BCI user and online prosthesis simulator; active DR and over-wide ranges; robust adversarial RL; survey of zero-shot generalisation in RL; autonomy-infused teleoperation for BCI.
