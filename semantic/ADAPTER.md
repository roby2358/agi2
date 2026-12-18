# Conversational name recall

Run `OMP_NUM_THREADS=2 python train_adapter.py` from semantic. The script trains a tiny character model with deliberately inconsistent answers, adds rank-eight adapters to the four attention projections and both feed-forward layers in each block, and tunes only those adapter matrices. Hyperparameters are in resources/lora.toml. The ignored trained directory receives names_base.pt, names_adapter.pt and names_merged.pt. Attach the configured adapters to the same base before loading the adapter-only state with strict=False.

The pilot used six names, rank four and 200 updates. Recall improved from 2/12 to 7/12 seen prompts and fell from 1/6 to 0/6 unseen combinations. The second run used 24 names, disabled dropout and trained 500 steps. Each name appears in two of three templates during adaptation. Exact greedy recall rose from 1/48 to 43/48 seen combinations and from 0/24 to 2/24 held-out combinations. For Ada the model answered correctly after “call me” and “it is” but returned Yan after “i am”.

All 72 generated replies survived merging the 13,824 trained parameters. The probe's maximum logit change was 0.000019 or less. This verifies adapter training and merge. Most improvement was memorization. Reliable conversational generalization remains unsolved. The two runs vary multiple factors so the change cannot be attributed to rank alone.
