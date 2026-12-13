# SemanticTwin

An environment-aware digital twin and intelligent beam management research platform.

[Open the public demo](https://a2b-space.github.io/SemanticTwin/) to explore the city, replay ambulance beam-tracking decisions, and download the research results.

## Current state

The project contains a landing page, an interactive 3D Digital Twin, a dual-model studio for MLP-1 and MLP-2, an ambulance replay, and a research results dashboard.

The Digital Twin models an urban block with four buildings, distributed radio nodes, and simulated traffic. The CAD-style viewport uses WebGL2 with a lightweight canvas fallback. Traffic starts with 10 cars, and the target slider ranges from 5 to 15. Cars choose routes at junctions and queue for traffic. The node slider starts at 4 and supports 3 to 12 nodes. A local Sionna RT service can use the live scene state to compute fresh propagation paths.

## Preview the GUI

From the repository root, run `python -m http.server 8000 --bind 127.0.0.1` and open [the overview](http://127.0.0.1:8000/index.html). The ambulance replay, research plots, and CSV exports use the included browser assets. Live channel capture, training, and model inference use the integrated local workspace below.

## Open the integrated workspace

Run `python workspace_server.py` from the repository root with the Python environment used for Sionna RT 2.2.0, PyTorch, NumPy, pandas, PyArrow, and websockets. Open [the workspace overview](http://127.0.0.1:8881/index.html). On Windows with Ubuntu 24.04 in WSL, **Open Digital Twin.cmd** starts the workspace with the Python executable at `~/sionna_project/.venv/bin/python` inside WSL. Set `SEMANTICTWIN_WSL_PYTHON` to use a different executable.

The repository includes the 52-beam codebook and precomputed visualization assets. New captures and checkpoints are stored locally under `data/`. The local API lists reusable completed captures at `http://127.0.0.1:8797/api/datasets`, and service logs are under `data/service_logs/`.

1. To reuse existing captures, open Model Studio immediately. To add data, choose a sampling interval and click **Capture three scenarios**. Keep the Twin open for 10 active minutes, divided into 200 seconds each for balanced, dense and sparse. Pause suspends the timer. Stop saves the current partition and cancels the remaining scenarios.
2. In **MLP1**, prepare the saved captures, train, and evaluate the best checkpoint. **Run prediction** displays path survival and quality by horizon.
3. In **MLP2**, prepare the RT-derived beam labels using the completed MLP-1 weights and their scenario split, then train and evaluate. **Run prediction** displays the nine highest-scoring candidates for the selected held-out sample. After adding captures, train MLP-1 on the updated dataset before preparing MLP-2.
4. **Deploy models to Twin** pins the paired checkpoints locally. During acquisition, live rankings use the most recent target observations. **Run reporting-policy experiment** replays held-out decisions with the deployed pair. Reports persist beside the MLP-2 checkpoint as `policy_experiment.json`. The dashboard also displays the archived DeepSense Unit 3 reference on its own observations.

## Ambulance replay and research results

The overview links to the ambulance replay and research results under **Research experiments**. The ambulance page uses the city renderer to replay two paired, held-out single-vehicle traces with simulated dispatch priority. Select an episode, scheduling policy, and probe cadence. The status panel follows the recorded vehicle positions and displays held node–beam pairs, probe assignments, and threshold status.

The results page includes the original paper's prediction, node-selection, and feedback plots alongside the ambulance comparison. **Download CSV** exports the current selection directly. **Save CSV** keeps a copy in the current browser on this local address, available through **Download saved CSV**. The ambulance page exports decisions for its selected episode, and the results page exports the selected aggregate dataset.

The [ambulance experiment](experiments/ambulance/README.md) includes the evaluation script, aggregate comparison CSV, and episode manifest.


## Files

- `index.html` — page structure and inline SVG city illustration.
- `styles.css` — near-black and white visual system, responsive layout, and motion effects.
- `script.js` — scroll reveals, progress indicator, active section navigation, click ripples, and illustration parallax.
- `twin.html` — separate Digital Twin page, opened in a new tab by the landing page.
- `twin.css` — Digital Twin controls, dark Terax-inspired styling, and responsive layouts.
- `twin-cad.css` — CAD viewport styling layered over the Digital Twin interface.
- `twin.js` — isometric canvas minimodel, node markers, antenna, traffic, and orbit controls.
- `twin-ui.js` — responsive slider readouts and gooey bubble animation, independent of 3D startup.
- `acquisition_server.py` — optional local Sionna RT 2.2.0 WebSocket bridge and incremental Parquet writer.
- `training.html`, `training.css`, `training.js`, `mlp2-dashboard.css`, `mlp2-dashboard.js` — dual-model research dashboard; MLP-1 retains its existing training workflow, while MLP-2 displays its own assets, training state, evaluation, and synchronized recorded-timeline view.
- `mlp1_data.py`, `mlp1_model.py`, `mlp1_training.py`, `mlp1_backend.py`, `mlp1_server.py` — raw-data inspection, conservative association and target generation, UAMSN model, PyTorch trainer, and local HTTP/SSE interface.
- `mlp1_inference.py` — frozen MLP-1 checkpoint loader for downstream prediction; MLP-1 weights and architecture are unchanged.
- `mlp2_model.py`, `mlp2_data.py`, `mlp2_training.py`, `mlp2_backend.py` — four-stage temporal beam-ranking model, strict codebook/beam-label data gates, scenario-level preparation, masked ranking objective, training, checkpoint and evaluation services.

Motion respects the visitor's reduced-motion system preference.

## Research context

The planned research direction is uncertainty-aware multipath survival prediction for reliable mmWave beam management under sparse feedback, extended to distributed wireless nodes. Existing semantic extension work is linked from the research section to the [5G-PBL-Sionna-Codes repository](https://github.com/A2B-Space/5G-PBL-Sionna-Codes/tree/main/environment_semantic_extension).
# Live Sionna RT path acquisition

The digital twin includes an optional local WebSocket bridge that computes fresh Sionna RT paths from the GUI's synchronized scene state. It is a data acquisition PoC only; it does not train a model or read any prior generated path dataset.

The service writes completed runs beneath `data/live_acquisitions/`. Each frame is committed as scene, paths and associations Parquet files. The run manifest records versions, geometry, sampling and validation status.

The GUI's distributed nodes are the Sionna transmitters. One currently selected car is the receiver; if it exits the scene, the GUI selects the next live car and the receiver identity changes in the frame records. The central decorative mast is not counted as a transmitter. The four GUI buildings are recreated as rectangular Mitsuba boxes using their current dimensions and positions. All cars, node poses, velocities, roads, and traffic counts are stored with each scene frame. For this PoC, non-target moving vehicles are context metadata and are not dynamic RF blockers. The capture panel offers reproducible sparse, balanced and dense node/traffic profiles; each capture stores a unique scenario ID and its profile configuration.

The path table stores complex channel coefficients (real/imaginary, magnitude, phase), delay, Sionna Doppler, arrival/departure angles, interaction types, object and primitive IDs, interaction vertices, derived path length, and heuristic path-track fields. Values and angle units follow Sionna RT. Frame timestamps come from the GUI simulation clock; wall-clock UTC is stored separately.

This service targets Sionna RT 2.2.0 and uses a single solver worker to avoid overlapping PathSolver work. Verify the first output run's `run_manifest.json` and Parquet rows before using it as an ML dataset.

## MLP-1 and MLP-2 Model Studio

The **Model Training** link opens `training.html`. Its two tabs keep MLP-1 and MLP-2 states separate. The MLP-1 backend reads completed manifests under `data/live_acquisitions/`, leaves raw captures untouched, and writes prepared datasets/checkpoints under `data/mlp1/`. It rebuilds adjacent-frame one-to-one path matches instead of trusting raw path indices. Sequence length is 10 observations; future offsets are +1, +3 and +5 observations. Path quality is `20 log10(|complex path coefficient|)` in relative dB, not dBm.


MLP-1 uses a shared per-path feature encoder, a separate UE/TRP/scene context encoder, feature fusion at each observation, then a **2-layer unidirectional LSTM (2 × 128 hidden units)** over the 10-observation sequence for each path group. Its heads produce horizon-specific survival logits, future path-quality mean/log variance, and a 64-dimensional path embedding. Checkpoints store architecture version 2 and are validated before resume/evaluation; old one-layer checkpoints must be retrained and cannot be loaded as the current model.

### MLP-2 status and required acquisition data

MLP-2 is implemented as four connected model stages: path-wise temporal encoding with a shared unidirectional 128-unit LSTM; softmax gated fusion of Digital Twin, vehicle, and MLP-1 multipath streams; per-TRP path attention conditioned on TRP/beam identities and direction similarity; and a shared masked TRP–beam relevance scorer. Checkpoints retain model configuration, training-only normalization, split manifest and frozen MLP-1 provenance. The ranking objective uses future spectral efficiency `log2(1 + 10^(SINR_dB/10))` at the declared observation offset, with utility-soft-target listwise cross entropy. Top-1/3/5/7/9 are evaluation cutoffs over the same complete candidate ranking.

Beam labels are simulated from complex Sionna RT paths for the two lowest numbered distributed nodes. Each of the 52 S3 beamforming vectors is applied to a modeled fixed global 8 × 8 half-wavelength array at the next observation. Utility is spectral efficiency under 0 dBm transmit power, −94 dBm receiver noise and orthogonal transmissions. The reporting experiment compares every observation, every fifth observation, three time intervals and a frozen Jensen–Shannon divergence threshold of 0.005. It holds the last transmitted ranking across skipped reports and resets at each trajectory boundary or observation gap.

MLP-2 architecture and integration checks can be run with `python work/mlp2_verification.py`. Its synthetic candidate tensors validate shapes, gradients, masking and checkpoint round-trip only; they are not model performance evidence or a training smoke test. The script separately loads the actual completed MLP-1 checkpoint and infers on held-out MLP-1 inputs.
