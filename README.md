# hightide
Extract wave parameters from images

# Scope
## Background
Hydroxyl (OH) airglow is a chemiluminescent layer in the mesosphere (~87 km altitude) and a tracer for
middle-atmosphere dynamics. Atmospheric gravity waves passing through this layer produce translucent,
overlapping wave patterns in all-sky imagery. Locally, these patterns can be approximated as a linear
superposition of N 2D plane waves (subwaves), each described by its amplitude, wavelength, propagation
angle, period and phase. Recovering these parameters is relevant for studying atmospheric energy
transport and for sky-correction at ground-based observatories such as the Very Large Telescope (VLT).

This project follows an analysis-by-synthesis approach: wave parameters are estimated by rendering
image time series with a fully differentiable PyTorch wave simulator and backpropagating the
reconstruction loss between rendered and observed images directly into the parameters.

## Objectives
1. **Phase prediction**: For a time series of images of overlapping waves, predict the phases of all
   subwaves, given their remaining parameters (amplitude, wavelength, angle, period).
2. **Robustness to perturbed parameters**: Predict the phases when the remaining parameters are not
   known exactly but perturbed (offset from ground truth), and evaluate how prediction quality degrades
   with the magnitude of the perturbation (e.g. Monte Carlo and boundary-search experiments).
3. **Parameter refinement**: Jointly optimize the perturbed parameters of all subwaves together with the
   phases, so that the estimates move back towards the ground-truth values.

# Setup
Set up the virtual environment and install the required dependencies.
```bash
uv venv --python 3.13 venv
source venv/bin/activate
uv pip install -r requirements.txt
```

# Generate Dataset
To generate the dataset containing timeseries of overlapping waves, run following command.
```bash
python3 -m src.dataset.generate_dataset
```

# Predict Phases
To predict the phases of the waves in the dataset, run following command.\
For each wave timeseries, made up of timesteps each containing an image of overlapping waves, it predicts the phases of all waves.
```bash
python3 -m src.predict_phases.phase_predictor
```

# TODOs
* Save original wave params and predicted wave params and approx. wave params and compare
* 1 deg or more might be good (sufficient)
