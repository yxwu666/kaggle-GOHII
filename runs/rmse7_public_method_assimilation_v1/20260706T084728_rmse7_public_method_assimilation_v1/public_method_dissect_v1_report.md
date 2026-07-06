# Public Top Method Dissection V1

Static Kaggle pages confirm the public notebook titles, URLs, and visible LB-style labels, but most pages render code through Kaggle's JS shell. The table therefore separates visible metadata from component inference.

## Key Pattern

The common bedrock is not a bigger generic direct model. The visible high-scoring ecosystem clusters around target-free TVT alignment, geological/formation rulers, multi-scale GR matching, beam/PF latent trajectory search, and later blending.

## Sources

- [Public Score ROGII [LB: 7.159]](https://www.kaggle.com/code/aevionlabs/public-score-rogii-lb-7-159) LB~7.159: public high-LB packaged/blended submit; exact internals not visible from static page
- [rogii [lb: 7.201]](https://www.kaggle.com/code/baidalinadilzhan/rogii-lb-7-201) LB~7.201: public 7.2 continuation/rebuild package; exact internals not visible from static page
- [Fork the ruler, not the model](https://www.kaggle.com/code/georgymamarin/fork-the-ruler-not-the-model/comments): ruler-first geological alignment
- [ROGII DWT-based 9.251](https://www.kaggle.com/code/nihilisticneuralnet/9-251-rogii-wellbore-geology-prediction-dwt-based) LB~9.251: DWT/wavelet multi-scale GR alignment
- [Target-Free Alignment for TVT](https://www.kaggle.com/code/pilkwang/rogii-eda-target-free-alignment-for-tvt) LB~8.0: target-free TVT/geosteering alignment
- [Triple-Signal Beam Search + Dual PF + LightGBM](https://www.kaggle.com/code/shinyanagai123/triple-signal-beam-search-dual-pf-lightgbm): beam search + dual particle filter + LightGBM
- [Super Solution TOP3](https://www.kaggle.com/code/romantamrazov/rogii-super-solution-lb-top-3): top solution package/blend
- [AeroRidge Engine](https://www.kaggle.com/code/svanikkolli/aeroridge-engine-v3) LB~9.609: ridge/plane/formation-aware geometric engine
- [h-blend v2](https://www.kaggle.com/code/nina2025/rogii-h-blend-v2): blend of public high-scoring experts
- [sp45-fleongg blend](https://www.kaggle.com/code/pixiux/rogii-sp45-fleongg-blend-v2) LB~7.5: dual public pipeline blend

## Local Implication

The first local validation should focus on ruler/alignment experts that can be scored as independent OOF candidates. Blindly scaling the current 13.50 ensemble is unlikely to close a 6+ RMSE gap.
