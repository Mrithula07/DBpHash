# DBpHash: Dual-Band Perceptual Hashing for Blockchain-Based Copyright Protection

This repository contains the implementation of the **DBpHash framework** proposed in our paper:

**"DBpHash: A Blockchain-Based Dual-Band Perceptual Hashing Framework for Copyright Protection of Purely Chromatic Background Images"** 

---

## 📁 Repository Structure

* `dbphash_system/`
  Contains the **core perceptual hashing pipeline**, including:

  * DCT-based feature extraction
  * Mid and high-frequency band modeling
  * Parameter training (weights and threshold γ)
  * Evaluation scripts

* `dbphash_dapp/`
  Contains the **final blockchain-integrated application**, including:

  * Smart contracts (Ethereum)
  * IPFS integration
  * Registration and verification pipeline

---

## ⚙️ Important Note on Training vs Deployment

The **dbphash_system module is used for training**:

* Learns:

  * Band weights (w_mid, w_high)
  * Decision threshold (γ)
* Based on statistical analysis of genuine and imposter distributions

Once learned, these parameters are:

➡️ **Fixed and embedded into the final system (`dbphash_dapp`)**
➡️ No retraining is performed during deployment

This design ensures:

* Deterministic behavior
* Consistency with blockchain immutability constraints
* Reproducibility of results

---

## 🔗 System Overview

The framework follows the architecture described in the paper:

* Hash generation and similarity computation are performed **off-chain**
* Ownership records are stored **on-chain (Ethereum)**
* Image data is stored **off-chain (IPFS)**

---

## 📊 Datasets

* PCBI Dataset
* BSDS500
* DTD

Used for evaluation and cross-dataset validation.

---

## 📌 Citation

If you use this work, please cite:

```
@article{dbphash2025,
  title={DBpHash: A Blockchain-Based Dual-Band Perceptual Hashing Framework},
  author={Nainar, Mrithulasree and others},
  journal={Scientific Reports},
  year={2025}
}
```

---

## 📜 License

MIT License 

---
