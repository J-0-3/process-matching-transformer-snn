# Siamese Transformers for Process Fingerprinting with Runtime Resource Utilisation Metrics

This codebase is comprised of a number of Python files, a dataset, two CSVs of results, and a Jupyter notebook. All code was run
on Google Colab. 

In order to reproduce my experiments, you will need to upload the full contents of this Git repo to a Google Colab environment.
Then, you must add a valid Weight and Biases API key to the Google Colab secrets under the name WANDB_API_KEY. After doing this, 
all experiments can be reproduced by simply running all cells in the notebook in series. The hyperparameter sweep (sweep.py) will
take around 11 hours on an A100 GPU, while the kfold CV (kfold.py) takes around 7. 

Alternatively, to run the code locally, login to wandb using the wandb CLI, and then just run the scripts as shown in the notebook. 

To install all requirements needed to run the experiments, run the following command as in the notebook.

```bash
pip install lightning torch numpy pandas pytorch-metric-learning torchmetrics faiss-gpu-cu12 scikit-learn
```
