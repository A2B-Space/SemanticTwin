# SemanticTwin multi-ambulance scheduling
## Preliminary paired-trace experiment

### What was integrated

The experiment uses the expanded SemanticTwin MLP-1 and MLP-2 checkpoints, with both frozen. Existing MLP-1 tokens describe next-observation path survival, mean gain and log variance. MLP-2 produces an ordered 104-candidate joint node–beam list per track and decision. A scheduler above the two models assigns a shared probe opportunity based on simulated dispatch priority and a forecast of link risk. A regular age check gives long-waiting links a chance to refresh.

The scheduler fits a logistic model on the training split only. Its outcome is whether the candidate utility at the next observation is below 1 bit/s/Hz, equivalent to a modeled 0 dB SNR under the utility formula. Features include the candidate's MLP-2 score, its gap from the best score, and matched-node path survival, predicted gain and log variance. The path summary weights rays by expected gain and angular alignment with the beam. For each ambulance the policy estimates failure probability for the held beam and the smallest predicted risk in its Top-3. Its score is:

```
priority * (0.25 + 0.5 * risk_of_held_beam + attainable_risk_reduction)
    + 0.2 * normalized_age

attainable_risk_reduction = max(0, risk_of_held_beam - min_top3_risk)
```

Priority is 2 for the high-priority ambulance and 1 for the other. Simulated priority rotates every eight evaluated slots. At a probe opportunity, the model-based policies first serve the oldest link if its age reaches five probe periods. These are pilot design settings. The score-risk comparison uses the same scheduler with a risk model fit using only the MLP-2 score and score gap. MLP-2 itself still consumes the original MLP-1 tokens.

### Methods and scope

- Inputs come from the expanded scenario-held-out set (162 eligible observations across four original runs). The two longest distinct traces have sufficient contiguous data to pair. Twenty replay episodes come from aligning contiguous segments at their starts and ends and reversing the initial dispatch role. The experiment aggregates 396 scored slots per role. Some original channel observations occur in more than one episode.
- Dispatch labels and shared contention are simulated. The two independent propagation traces supply channel and model input data. The original capture service tracks one receiver at a time. The paired replay models no simultaneous over-the-air transmissions or mutual interference.
- Every policy starts each episode with the same three-probe warm start per ambulance, excluded from the scored slots and probe count. Thereafter one shared opportunity is available every one or two slots. Each opportunity costs three candidate probes. At that opportunity the selected vehicle installs the strongest candidate measured among its top three at the next observation. The remaining vehicle keeps its incumbent beam. This is an idealized measurement-and-apply transaction with immediate effect at the next observation. Future outcomes are used only for the selected candidates' measurement and evaluation. The scheduler has access to causal MLP forecasts.
- Outage is the fraction of scored slots with held-beam modeled utility below 1 bit/s/Hz. These are descriptive results from reused trace segments. Probe counts exclude warm-up. No NR air-interface airtime or application packet latency is inferred.

### Matched-budget results

| Probe budget | Policy | High-priority outage | Other ambulance outage | High-priority mean utility | Other mean utility |
|---:|---|---:|---:|---:|---:|
| 1,188 | Periodic round-robin | 20.96% | 20.96% | 3.221 | 3.221 |
| 1,188 | Dispatch only | 18.43% | 30.05% | 3.366 | 2.624 |
| 1,188 | Dispatch + MLP-2 score risk | 19.95% | 23.99% | 3.261 | 2.915 |
| 1,188 | Dispatch + path forecast risk | 19.19% | 25.25% | 3.299 | 2.854 |
| 600 | Periodic round-robin | 26.01% | 26.01% | 2.810 | 2.810 |
| 600 | Dispatch only | 19.44% | 52.78% | 3.261 | 1.536 |
| 600 | Dispatch + MLP-2 score risk | 21.46% | 30.30% | 3.062 | 2.494 |
| 600 | Dispatch + path forecast risk | 20.71% | 34.09% | 3.107 | 2.360 |

Mean utility is in modeled bit/s/Hz. Percentage-point differences below use the unrounded CSV values.

- At 600 probes, the path-forecast policy cut high-priority outage by 5.30 percentage points relative to round-robin. Other-ambulance outage increased by 8.08 points.
- At the same 600 probes, the path-forecast policy cut other-ambulance outage by 18.69 points relative to dispatch-only scheduling. High-priority outage rose by 1.26 points.
- Compared with the score-only risk scheduler at 600 probes, explicit path inputs reduced high-priority outage by 0.76 points and increased other-ambulance outage by 3.79 points.
- At 600 probes the forecast policy used 49.5% fewer scored probes than round-robin at 1,188 probes, with similar high-priority outage (20.71% vs. 20.96%). Other-ambulance outage increased (34.09% vs. 20.96%). This is an illustrative operating-point comparison.

### What to say about published 5G work

The study *5G-Enabled Healthcare in Mobile Scenarios* assigns higher transmission scheduling priority to ambulance users. Its dispatch-priority idea motivates the priority-only comparison here. Its scheduler, network model, and measured quantities differ from this paired beam-probing replay. The experiment also uses a periodic round-robin scheduling control as a reference. All four replay policies use the same SemanticTwin shortlists to isolate the effect of allocating probe opportunities.

Quoting published figures belongs in a separate context table. Hiam et al. report up to +3.80 percentage points in candidate-set accuracy and −2.06 percentage points in outage at matched probing overhead on DeepSense Scenario 8. Their policy adapts how many beams to probe for a link. Here the policy allocates the next fixed Top-3 probe opportunity across links. The denominators and comparators differ.

- 5G connected-ambulance scheduling: https://pmc.ncbi.nlm.nih.gov/articles/PMC11098004/
- Learning-assisted mmWave vehicle scheduling and beamforming: https://ieeexplore.ieee.org/document/10458378
- Confidence-guided probe shortlist: https://arxiv.org/abs/2610.21880

### Reproduce

With the original expanded dataset and frozen checkpoints available in the repository's local `data/` tree, run `python experiments/ambulance/ambulance_replay.py` from the repository root. The script needs NumPy, PyTorch and scikit-learn. It checks checkpoint provenance and regenerates the results CSV, episode manifest and browser replay asset. The included results and replay can be viewed without the original training files.
