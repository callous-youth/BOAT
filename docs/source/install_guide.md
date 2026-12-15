# Installation and Usage Guide

## 🔨 Installation

To install BOAT (PyTorch version), we recommend using a virtual environment.

### 1. Create Environment
```bash
conda create -n boat python=3.12
conda activate boat
```
> **Note:** `examples/L2_Reg` additionally requires `scikit-learn` (`pip install scikit-learn`).

> **Note:** `examples/meta_learning` requires `torchmeta==1.8.0` and is recommended to run with `torch==1.9.1+cu111` and `python==3.8`.

> **Note:** [LLM fine-tuning](llm_finetuning_example.md) requires a CUDA GPU and extra Python packages. The first run downloads Pythia-1B and AG News.

### 2. Install BOAT
You can install the latest stable version from PyPI or the latest development version from *GitHub*:
```bash
# Install from PyPI
pip install boat-torch

# Or install from Source
git clone https://github.com/callous-youth/BOAT.git
cd BOAT
pip install -e .
# Note: For `examples/meta_learning`, we recommend using `torchmeta==1.8.0` with `torch==1.9.1+cu111`, `python==3.8`.
```

## ✅ Quick Verification

Run the following commands from the root directory of the BOAT repository:

```bash
python examples/data_hyper_cleaning/data_hyper_cleaning.py --gm_op NGD --na_op RAD

python examples/L2_Reg/l2_regularization.py --gm_op NGD --na_op RAD

python examples/meta_learning/meta_learning.py --fo_op GAFFO

python examples/llm_finetuning/llm_finetuning.py --na_op CG --steps 10
```
Note: The test_*.py files under the data hyper-cleaning and
meta-learning example directories are pytest coverage tests used by GitHub
Actions. Reviewers and users should run the example commands above instead
of invoking these CI test files directly.


##  ⚡ **How to Use BOAT**

### **1. Load Configuration Files**
BOAT relies on two key configuration files:
- `boat_config.json`: Specifies optimization strategies and dynamic/hyper-gradient operations.
- `loss_config.json`: Defines the loss functions for both levels of the BLO process.  
```python
import os
import json
import boat_torch as boat

# Load configuration files
with open("path_to_configs/boat_config.json", "r") as f:
    boat_config = json.load(f)

with open("path_to_configs/loss_config.json", "r") as f:
    loss_config = json.load(f)
```

### **2. Define Models and Optimizers**
You need to specify both the upper-level and lower-level models along with their respective optimizers.

```python
import torch

# Define models
upper_model = UpperModel(*args, **kwargs)  # Replace with your upper-level model
lower_model = LowerModel(*args, **kwargs)  # Replace with your lower-level model

# Define optimizers
upper_opt = torch.optim.Adam(upper_model.parameters(), lr=0.01)
lower_opt = torch.optim.SGD(lower_model.parameters(), lr=0.01)
```

### **3. Customize BOAT Configuration**
Modify the boat_config to include your gradient mapping and numerical approximation opreation, as well as model and variable details.

```python
# Example gradient mapping and numerical approximation opreation Combination.
gm_op = ["NGD", "DI", "GDA"]  # Dynamic Methods (Demo Only)
na_op = ["RGT","RAD"]          # Hyper-Gradient Methods (Demo Only)

# NOTE:
# - gm_op / na_op select valid GM-OL and NA-OL operator combinations.
# - The execution order is internally resolved by BOAT priority rules.
# - First-order methods (FO-OL), e.g., ["VSO", "VFO", "MESO", "PGDO", "ALTO", "GAFFO"],
#   are alternative optimization strategies and should generally not be
#   enabled together with na_op.

# Add methods and model details to the configuration
boat_config["gm_op"] = gm_op
boat_config["na_op"] = na_op
boat_config["lower_level_model"] = lower_model
boat_config["upper_level_model"] = upper_model
boat_config["lower_level_opt"] = lower_opt
boat_config["upper_level_opt"] = upper_opt
boat_config["lower_level_var"] = list(lower_model.parameters())
boat_config["upper_level_var"] = list(upper_model.parameters())

# Initialize the BOAT core
b_optimizer = boat.Problem(boat_config, loss_config)
```

### **4. Initialize the BOAT Problem**
Modify the boat_config to include your gradient mapping and numerical approximation opreation, as well as model and variable details.

```python
# Initialize the problem
b_optimizer = boat.Problem(boat_config, loss_config)

# Build solvers for lower and upper levels
b_optimizer.build_ll_solver()  # Lower-level solver
b_optimizer.build_ul_solver()  # Upper-level solver
```

### **5. Define Data Feeds**
Prepare the data feeds for both levels of the BLO process, which was further fed into the the upper-level  and lower-level objective functions. 

```python
# Define data feeds (Demo Only)
ul_feed_dict = {"data": upper_level_data, "target": upper_level_target}
ll_feed_dict = {"data": lower_level_data, "target": lower_level_target}
```

### **6. Run the Optimization Loop**
Execute the optimization loop, optionally customizing the solver strategy for gradient mapping operations.

```python
# Set number of iterations
iterations = 1000

# Optimization loop (Demo Only)
for x_itr in range(iterations):
    # Run a single optimization iteration
    loss, run_time = b_optimizer.run_iter(ll_feed_dict, ul_feed_dict, current_iter=x_itr)

```
