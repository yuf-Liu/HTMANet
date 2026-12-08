# HTMANet: Interpretable Multi-Species Ecotoxicity Prediction via Hierarchical Attention Networks

<p align="center">
  <a href="img/overview.png">
    <img src="img/overview.png" alt="HTMANet Architecture" width="90%">
  </a>
</p>

<h2> 1. Model Training </h2>

To train HTMANet, run:

python train.py

The training script handles the model training procedure, including data loading, model optimization, and checkpoint saving.

Please ensure that the dataset and configuration paths are correctly specified before starting training.

<h2> 2. Model Prediction </h2>

After training, use the prediction script to perform ecotoxicity prediction:

python predict.py

Make sure that the trained model checkpoint and input data are available at the paths specified in the prediction script.

For detailed command-line arguments and configuration options, please refer to the corresponding Python scripts.
