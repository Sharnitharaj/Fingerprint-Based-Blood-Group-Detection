# Blood Group Classifier

This repository contains a Flask application and a TensorFlow model that
predicts a person's blood group from finger images.  Originally trained
in Google Colab, the idea now is to be able to do all data processing,
training, and serving locally inside VS Code.

---

## Setting up your local environment

1. **Create a virtual environment**:  
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1    # on Windows using PowerShell
   ```

2. **Install dependencies**:  
   ```powershell
   pip install -r requirements.txt
   ```

   If you need additional packages for augmentation or other tasks, just
   add them here and re-run.

3. **Verify the interpreter**:  
   Open the command palette (`Ctrl+Shift+P`) and run `Python: Select
   Interpreter` to pick `venv` for this workspace.  VS Code will then use
   the same environment for running scripts and notebooks.

4. **(Optional) GPU support**:  
   If your machine has a compatible NVIDIA GPU, install the appropriate
   `tensorflow` build (e.g. `tensorflow-gpu`).  Make sure CUDA and cuDNN
   are set up correctly.  Otherwise the CPU-only build will work, just
   slower.

---

## Data and training

Place your training images in a directory tree such as:
```
mydata/
  train/
    A+/...
    A-/...
    AB+/...
    ...
  val/
    A+/...
    A-/...
    AB+/...
    ...
```
Each blood‑group is a subfolder containing the images for that class.
The script `train.py` expects this structure.

Run the training script from the workspace root:
```powershell
python train.py --data-dir path\to\mydata --epochs 20 --batch 16
```
The model will be saved to `bloodgroup/models/vggbest_model.h5` by
default.  You can change the `--output` argument if you want a different
name.

You can also open `train.py` as a regular Python file or convert it to a
notebook (`.ipynb`) by right‑clicking in the editor and choosing
*Create New Blank Notebook*, then copying the contents over.  VS Code's
built‑in Jupyter support allows you to run cells interactively, similar
to Colab.

### Inspecting the model

Use `inspect_model.py` to print a summary:
```powershell
python inspect_model.py
```
This is handy to verify the output layer matches the number of classes
and that the network architecture is what you expect.

---

## Prediction and serving

The Flask app is located in `bloodgroup/app.py`.  To test predictions
locally, either hit the `/prediction` endpoint with a POST request or run
`test_infer.py` which loads the model and prints logits/softmax
probabilities for a few sample images in `test_images/`.

From now on, all of the workflow that was done in Colab can be handled
within this workspace and VS Code:

* Write preprocessing code in new modules or notebooks.
* Train the model with `train.py`.
* Evaluate on validation/test sets and inspect metrics.
* Update the Flask app if you change the preprocessing or class order.

That should make things much less confusing than bouncing back and forth
between Colab and your local files.

---

### Tips

* Use VS Code's **Run Python File** or **Run Selection/Line in Python
  Terminal** commands to execute code quickly.
* Keep your dataset paths relative to the workspace so scripts run from
the root without modification.
* If you want a graphical view of training progress, install and use
  TensorBoard (`tensorboard --logdir logs/`).  Logging is trivial to add
  to `train.py` with a `TensorBoard` callback.

Good luck, and feel free to ask if you need help adapting your Colab
notebook into a local script or notebook!