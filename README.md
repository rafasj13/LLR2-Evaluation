# A fully unsupervised concept drift detector via Bayesian networks for machine condition monitoring

## 📖 Description

This repository contains the synthetic drifted datasets and experimental results

## ✨ Features

- plot_synthetic_drifts.ipynb: This notebook collects the synthetic and ablation results and generate Tables and plots
- plot_aingura_drifts: This notebook collects the industrial results and generate Tables and plots
- plot_synthetic_fdr: This notebook collects the location evaluation results and generate plots


## 💡 Usage
- The synthetic drifted datasets are in datasets/synthetic2
- The functions to generate synthetic data and drifted datasets are in util_files/synthetic_networks.py and util_files/network_drifts.py
- util_files/util_plot.py is a support script for collecting, framing and ploting the results

- results/tex2 contains the Latex tables
- results/imgs2 contains all the figures
- results/networks2 contains all the reference and updated structures after each drift for the winners of each method, according to the ranking on Tables 4,5,6,7, and 10. The winners for the sliding update strategy are also included. 

