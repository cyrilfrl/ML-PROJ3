
EDA:
- [ ] multicollinearity (VIF)
- [ ] t-SNE, UMAP

Features:
- [x] nb records?
- [ ] same record id doesn't mean same record, take sequentially same record_id if change new row, don't use as key
- [ ] algorithm to compute 'heading' missing values
- [ ] "sog_interp", "cog_interp" statistics
- [ ] FFT coefficients
- [ ] noise to input for the category (overfitting on test set w.r.t. noise ?)

- [ ] length/width ratio, vessel length x width, 
- [x] cargo brake more to fish, percentage of time SOG < 1 knot, ....
    Percentage of time with SOG < 1 knot	Fishing vessels may spend time stationary or moving slowly


Models:
- [ ] tree, neural network, svm (linear and kernel), ensemble (random forest, boosting, stacking)

Submission:
- [ ] run on all the data (more data)

Use: uv run --project src/submission python src/submission/submission_final.py