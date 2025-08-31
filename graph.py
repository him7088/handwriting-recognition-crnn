import matplotlib.pyplot as plt
import re

# Your provided training log data as a multi-line string
training_log = """
Epoch 1/50 Summary:
  Train Loss: 3.2464
  Val Loss  : 2.7151
  Val Acc   : 13.58% (Exact Word Match)
  CER       : 0.8441
  WER       : 0.8642
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 2/50:  53% 1130/2152 [01:25<01:24, 12.03it/s, loss=2.71]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 2/50: 100% 2152/2152 [02:42<00:00, 13.25it/s, loss=3.07]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'th'
Label: 'little'
----------
Pred : 'th'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'th'
Label: 'The'
----------

Epoch 2/50 Summary:
  Train Loss: 2.7926
  Val Loss  : 2.3613
  Val Acc   : 16.19% (Exact Word Match)
  CER       : 0.7891
  WER       : 0.8381
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 3/50:  19% 401/2152 [00:30<02:08, 13.64it/s, loss=3]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 3/50: 100% 2152/2152 [02:41<00:00, 13.31it/s, loss=2.75]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'an'
Label: 'little'
----------
Pred : 'to'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'to'
Label: 'The'
----------

Epoch 3/50 Summary:
  Train Loss: 2.5603
  Val Loss  : 2.5497
  Val Acc   : 18.02% (Exact Word Match)
  CER       : 0.7538
  WER       : 0.8198
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
Epoch 4/50:  11% 234/2152 [00:18<02:20, 13.67it/s, loss=2.09]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 4/50: 100% 2152/2152 [02:41<00:00, 13.36it/s, loss=2.46]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'wae'
Label: 'little'
----------
Pred : 'the'
Label: 'Fig.'
----------
Pred : '-'
Label: '.'
----------
Pred : 'the'
Label: 'The'
----------

Epoch 4/50 Summary:
  Train Loss: 2.4478
  Val Loss  : 2.3440
  Val Acc   : 15.40% (Exact Word Match)
  CER       : 0.7387
  WER       : 0.8460
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 5/50:  66% 1416/2152 [01:46<00:54, 13.39it/s, loss=2.21]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 5/50: 100% 2152/2152 [02:41<00:00, 13.35it/s, loss=2.59]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'the'
Label: 'little'
----------
Pred : 'the'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'the'
Label: 'The'
----------

Epoch 5/50 Summary:
  Train Loss: 2.3668
  Val Loss  : 2.0975
  Val Acc   : 25.59% (Exact Word Match)
  CER       : 0.6876
  WER       : 0.7441
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 6/50:  70% 1501/2152 [01:52<00:46, 13.93it/s, loss=2.31]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 6/50: 100% 2152/2152 [02:40<00:00, 13.44it/s, loss=2.25]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'tie'
Label: 'little'
----------
Pred : 'th'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'th'
Label: 'The'
----------

Epoch 6/50 Summary:
  Train Loss: 2.2949
  Val Loss  : 2.1197
  Val Acc   : 22.72% (Exact Word Match)
  CER       : 0.6909
  WER       : 0.7728
Epoch 7/50:  36% 772/2152 [00:57<01:40, 13.80it/s, loss=2.6]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 7/50: 100% 2152/2152 [02:39<00:00, 13.45it/s, loss=2.88]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'tr'
Label: 'little'
----------
Pred : 'the'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'tr'
Label: 'The'
----------

Epoch 7/50 Summary:
  Train Loss: 2.2336
  Val Loss  : 2.4344
  Val Acc   : 15.67% (Exact Word Match)
  CER       : 0.7322
  WER       : 0.8433
Epoch 8/50:  54% 1152/2152 [01:26<01:11, 14.08it/s, loss=2.08]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 8/50: 100% 2152/2152 [02:40<00:00, 13.43it/s, loss=2.78]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'Wih'
Label: 'little'
----------
Pred : 'the'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'the'
Label: 'The'
----------

Epoch 8/50 Summary:
  Train Loss: 2.1741
  Val Loss  : 1.8527
  Val Acc   : 25.33% (Exact Word Match)
  CER       : 0.6562
  WER       : 0.7467
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 9/50:  35% 746/2152 [00:57<01:59, 11.76it/s, loss=2.25]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 9/50: 100% 2152/2152 [02:40<00:00, 13.37it/s, loss=1.83]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'fie'
Label: 'little'
----------
Pred : 'thg'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'the'
Label: 'The'
----------

Epoch 9/50 Summary:
  Train Loss: 2.1244
  Val Loss  : 1.8532
  Val Acc   : 29.24% (Exact Word Match)
  CER       : 0.6274
  WER       : 0.7076
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
Epoch 10/50:  70% 1509/2152 [01:52<00:52, 12.24it/s, loss=2.18]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 10/50: 100% 2152/2152 [02:39<00:00, 13.47it/s, loss=2.6]
                                               
--- Validation Examples ---
Pred : '"'
Label: ')'
----------
Pred : 'fih'
Label: 'little'
----------
Pred : 'bf'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'Mre'
Label: 'The'
----------

Epoch 10/50 Summary:
  Train Loss: 2.0600
  Val Loss  : 1.8178
  Val Acc   : 27.15% (Exact Word Match)
  CER       : 0.6313
  WER       : 0.7285
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 11/50:   2% 35/2152 [00:03<02:30, 14.05it/s, loss=1.54]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 11/50: 100% 2152/2152 [02:40<00:00, 13.44it/s, loss=1.53]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'lie'
Label: 'little'
----------
Pred : 'tir'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'the'
Label: 'The'
----------

Epoch 11/50 Summary:
  Train Loss: 1.9927
  Val Loss  : 1.7511
  Val Acc   : 27.94% (Exact Word Match)
  CER       : 0.5920
  WER       : 0.7206
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 12/50:   9% 183/2152 [00:14<02:34, 12.74it/s, loss=2.03]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 12/50: 100% 2152/2152 [02:40<00:00, 13.42it/s, loss=1.8]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'fie'
Label: 'little'
----------
Pred : 'is'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'the'
Label: 'The'
----------

Epoch 12/50 Summary:
  Train Loss: 1.9290
  Val Loss  : 1.6537
  Val Acc   : 29.50% (Exact Word Match)
  CER       : 0.5724
  WER       : 0.7050
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 13/50:  21% 451/2152 [00:34<02:21, 12.05it/s, loss=2]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 13/50: 100% 2152/2152 [02:40<00:00, 13.43it/s, loss=1.65]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'fie'
Label: 'little'
----------
Pred : 'Mir'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 13/50 Summary:
  Train Loss: 1.8658
  Val Loss  : 1.6846
  Val Acc   : 30.55% (Exact Word Match)
  CER       : 0.5658
  WER       : 0.6945
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
Epoch 14/50:  75% 1613/2152 [01:59<00:39, 13.71it/s, loss=2.72]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 14/50: 100% 2152/2152 [02:39<00:00, 13.47it/s, loss=2.24]
                                               
--- Validation Examples ---
Pred : 'lite'
Label: 'little'
----------
Pred : 'Mr.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 14/50 Summary:
  Train Loss: 1.8086
  Val Loss  : 1.4660
  Val Acc   : 32.90% (Exact Word Match)
  CER       : 0.5363
  WER       : 0.6710
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 15/50:  58% 1255/2152 [01:33<01:03, 14.12it/s, loss=2.23]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 15/50: 100% 2152/2152 [02:39<00:00, 13.45it/s, loss=2.36]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'lie'
Label: 'little'
----------
Pred : 'It'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 15/50 Summary:
  Train Loss: 1.7469
  Val Loss  : 1.4569
  Val Acc   : 31.85% (Exact Word Match)
  CER       : 0.5416
  WER       : 0.6815
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 16/50:  89% 1917/2152 [02:21<00:19, 12.01it/s, loss=1.72]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 16/50: 100% 2152/2152 [02:39<00:00, 13.51it/s, loss=1.78]
                                               
--- Validation Examples ---
Pred : 'a'
Label: ')'
----------
Pred : 'lie'
Label: 'little'
----------
Pred : 'Mr.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 16/50 Summary:
  Train Loss: 1.7036
  Val Loss  : 1.5207
  Val Acc   : 28.98% (Exact Word Match)
  CER       : 0.5167
  WER       : 0.7102
Epoch 17/50:  15% 320/2152 [00:24<02:19, 13.17it/s, loss=1.64]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 17/50: 100% 2152/2152 [02:39<00:00, 13.50it/s, loss=2.46]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'litte'
Label: 'little'
----------
Pred : 'Tf'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 17/50 Summary:
  Train Loss: 1.6342
  Val Loss  : 1.2992
  Val Acc   : 34.73% (Exact Word Match)
  CER       : 0.4630
  WER       : 0.6527
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 18/50:  34% 734/2152 [00:54<01:40, 14.18it/s, loss=1.05]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 18/50: 100% 2152/2152 [02:38<00:00, 13.54it/s, loss=1.52]
                                               
--- Validation Examples ---
Pred : 'a'
Label: ')'
----------
Pred : 'litte'
Label: 'little'
----------
Pred : 'Ti.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 18/50 Summary:
  Train Loss: 1.5703
  Val Loss  : 1.2621
  Val Acc   : 37.08% (Exact Word Match)
  CER       : 0.4008
  WER       : 0.6292
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 19/50:  56% 1213/2152 [01:29<01:06, 14.15it/s, loss=1.42]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 19/50: 100% 2152/2152 [02:38<00:00, 13.54it/s, loss=1.49]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'litte'
Label: 'little'
----------
Pred : 'Tr.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 19/50 Summary:
  Train Loss: 1.5299
  Val Loss  : 1.1836
  Val Acc   : 36.03% (Exact Word Match)
  CER       : 0.4041
  WER       : 0.6397
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 20/50:  12% 259/2152 [00:19<02:15, 13.95it/s, loss=1.88]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 20/50: 100% 2152/2152 [02:38<00:00, 13.58it/s, loss=1.68]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'lite'
Label: 'little'
----------
Pred : 'Trg-'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 20/50 Summary:
  Train Loss: 1.4859
  Val Loss  : 1.0826
  Val Acc   : 37.60% (Exact Word Match)
  CER       : 0.3556
  WER       : 0.6240
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 21/50:  73% 1581/2152 [01:56<00:46, 12.40it/s, loss=1.99]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 21/50: 100% 2152/2152 [02:38<00:00, 13.60it/s, loss=2.13]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'litte'
Label: 'little'
----------
Pred : 'Tr.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 21/50 Summary:
  Train Loss: 1.4508
  Val Loss  : 1.1620
  Val Acc   : 37.60% (Exact Word Match)
  CER       : 0.3720
  WER       : 0.6240
Epoch 22/50:  76% 1640/2152 [02:01<00:36, 14.14it/s, loss=1.54]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 22/50: 100% 2152/2152 [02:38<00:00, 13.56it/s, loss=1.24]
                                               
--- Validation Examples ---
Pred : ')'
Label: ')'
----------
Pred : 'litte'
Label: 'little'
----------
Pred : 'Trg'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 22/50 Summary:
  Train Loss: 1.4342
  Val Loss  : 1.0650
  Val Acc   : 39.95% (Exact Word Match)
  CER       : 0.3386
  WER       : 0.6005
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 23/50:   5% 104/2152 [00:08<02:25, 14.09it/s, loss=1.55]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 23/50: 100% 2152/2152 [02:38<00:00, 13.57it/s, loss=0.977]
                                               
--- Validation Examples ---
Pred : 'I'
Label: ')'
----------
Pred : 'litte'
Label: 'little'
----------
Pred : 'ts'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 23/50 Summary:
  Train Loss: 1.4010
  Val Loss  : 1.0621
  Val Acc   : 41.25% (Exact Word Match)
  CER       : 0.3327
  WER       : 0.5875
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 24/50:  70% 1498/2152 [01:51<00:54, 11.92it/s, loss=1.65]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 24/50: 100% 2152/2152 [02:39<00:00, 13.53it/s, loss=1.96]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'littte'
Label: 'little'
----------
Pred : 'frs.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 24/50 Summary:
  Train Loss: 1.3779
  Val Loss  : 1.0549
  Val Acc   : 41.51% (Exact Word Match)
  CER       : 0.3268
  WER       : 0.5849
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 25/50:  85% 1828/2152 [02:15<00:22, 14.20it/s, loss=1.99]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 25/50: 100% 2152/2152 [02:38<00:00, 13.54it/s, loss=1.29]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'litle'
Label: 'little'
----------
Pred : 'M'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 25/50 Summary:
  Train Loss: 1.3615
  Val Loss  : 0.9346
  Val Acc   : 42.04% (Exact Word Match)
  CER       : 0.3209
  WER       : 0.5796
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 26/50:  60% 1282/2152 [01:34<01:01, 14.22it/s, loss=1.31]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 26/50: 100% 2152/2152 [02:38<00:00, 13.55it/s, loss=1.94]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'litte'
Label: 'little'
----------
Pred : 'Mi.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 26/50 Summary:
  Train Loss: 1.3390
  Val Loss  : 0.9655
  Val Acc   : 43.60% (Exact Word Match)
  CER       : 0.3078
  WER       : 0.5640
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
Epoch 27/50:   8% 166/2152 [00:12<02:25, 13.61it/s, loss=1.38]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 27/50: 100% 2152/2152 [02:37<00:00, 13.62it/s, loss=1.24]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'littte'
Label: 'little'
----------
Pred : 'fg.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 27/50 Summary:
  Train Loss: 1.3146
  Val Loss  : 0.9213
  Val Acc   : 45.43% (Exact Word Match)
  CER       : 0.2921
  WER       : 0.5457
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 28/50:  27% 587/2152 [00:44<02:05, 12.49it/s, loss=1.46]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 28/50: 100% 2152/2152 [02:38<00:00, 13.55it/s, loss=0.991]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'littte'
Label: 'little'
----------
Pred : 'Pig.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 28/50 Summary:
  Train Loss: 1.2995
  Val Loss  : 0.8146
  Val Acc   : 50.13% (Exact Word Match)
  CER       : 0.2626
  WER       : 0.4987
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 29/50:  89% 1911/2152 [02:20<00:17, 14.06it/s, loss=1.48]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 29/50: 100% 2152/2152 [02:38<00:00, 13.56it/s, loss=1.02]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'litte'
Label: 'little'
----------
Pred : 'This.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 29/50 Summary:
  Train Loss: 1.2902
  Val Loss  : 1.0068
  Val Acc   : 43.60% (Exact Word Match)
  CER       : 0.3045
  WER       : 0.5640
Epoch 30/50:  52% 1119/2152 [01:22<01:12, 14.28it/s, loss=1.21]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 30/50: 100% 2152/2152 [02:39<00:00, 13.52it/s, loss=1.33]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'litthe'
Label: 'little'
----------
Pred : 'Ti'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 30/50 Summary:
  Train Loss: 1.2731
  Val Loss  : 0.9905
  Val Acc   : 43.08% (Exact Word Match)
  CER       : 0.3039
  WER       : 0.5692
Epoch 31/50:  91% 1958/2152 [02:24<00:15, 12.59it/s, loss=1.17]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 31/50: 100% 2152/2152 [02:38<00:00, 13.56it/s, loss=1.28]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'little'
Label: 'little'
----------
Pred : 'Ttg'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 31/50 Summary:
  Train Loss: 1.2570
  Val Loss  : 0.9700
  Val Acc   : 44.91% (Exact Word Match)
  CER       : 0.3026
  WER       : 0.5509
Epoch 32/50:  67% 1433/2152 [01:46<00:50, 14.14it/s, loss=1.46]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 32/50: 100% 2152/2152 [02:39<00:00, 13.53it/s, loss=0.807]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'little'
Label: 'little'
----------
Pred : 'Pig.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 32/50 Summary:
  Train Loss: 1.1279
  Val Loss  : 0.8953
  Val Acc   : 47.00% (Exact Word Match)
  CER       : 0.2711
  WER       : 0.5300
Epoch 33/50:  37% 794/2152 [00:59<01:36, 14.02it/s, loss=0.48]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 33/50: 100% 2152/2152 [02:38<00:00, 13.56it/s, loss=0.711]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'little'
Label: 'little'
----------
Pred : 'Pig'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 33/50 Summary:
  Train Loss: 1.0984
  Val Loss  : 0.8260
  Val Acc   : 47.00% (Exact Word Match)
  CER       : 0.2672
  WER       : 0.5300
Epoch 34/50:  56% 1202/2152 [01:29<01:06, 14.27it/s, loss=0.752]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 34/50: 100% 2152/2152 [02:38<00:00, 13.54it/s, loss=0.804]
                                               
--- Validation Examples ---
Pred : ')'
Label: ')'
----------
Pred : 'little'
Label: 'little'
----------
Pred : 'Pig.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 34/50 Summary:
  Train Loss: 1.0952
  Val Loss  : 0.7851
  Val Acc   : 50.65% (Exact Word Match)
  CER       : 0.2547
  WER       : 0.4935
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 35/50:  51% 1099/2152 [01:21<01:14, 14.18it/s, loss=0.905]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 35/50: 100% 2152/2152 [02:39<00:00, 13.53it/s, loss=1.25]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'little'
Label: 'little'
----------
Pred : 'Pig.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 35/50 Summary:
  Train Loss: 1.0736
  Val Loss  : 0.9128
  Val Acc   : 48.56% (Exact Word Match)
  CER       : 0.2626
  WER       : 0.5144
Epoch 36/50:  66% 1410/2152 [01:44<00:52, 14.09it/s, loss=1.58]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 36/50: 100% 2152/2152 [02:39<00:00, 13.51it/s, loss=0.998]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'litle'
Label: 'little'
----------
Pred : 'Trg'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 36/50 Summary:
  Train Loss: 1.0699
  Val Loss  : 0.7771
  Val Acc   : 52.74% (Exact Word Match)
  CER       : 0.2423
  WER       : 0.4726
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 37/50:  18% 382/2152 [00:28<02:06, 13.98it/s, loss=0.671]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 37/50: 100% 2152/2152 [02:39<00:00, 13.52it/s, loss=1.38]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'litle'
Label: 'little'
----------
Pred : 'Fig.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 37/50 Summary:
  Train Loss: 1.0664
  Val Loss  : 0.7282
  Val Acc   : 54.31% (Exact Word Match)
  CER       : 0.2384
  WER       : 0.4569
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 38/50:  46% 990/2152 [01:14<01:20, 14.42it/s, loss=1.19]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 38/50: 100% 2152/2152 [02:39<00:00, 13.53it/s, loss=0.727]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'little'
Label: 'little'
----------
Pred : 'Mrg.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 38/50 Summary:
  Train Loss: 1.0608
  Val Loss  : 0.7380
  Val Acc   : 54.57% (Exact Word Match)
  CER       : 0.2292
  WER       : 0.4543
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
Epoch 39/50:  77% 1664/2152 [02:02<00:34, 14.02it/s, loss=0.964]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 39/50: 100% 2152/2152 [02:39<00:00, 13.53it/s, loss=1.28]

Epoch 39/50 Summary:
  Train Loss: 1.0570
  Val Loss  : 0.8070
  Val Acc   : 50.39% (Exact Word Match)
  CER       : 0.2338
  WER       : 0.4961
Epoch 40/50:  87% 1874/2152 [02:19<00:19, 13.94it/s, loss=1.03]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 40/50: 100% 2152/2152 [02:39<00:00, 13.47it/s, loss=1.09]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'little'
Label: 'little'
----------
Pred : 'Trg.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 40/50 Summary:
  Train Loss: 1.0533
  Val Loss  : 0.7546
  Val Acc   : 54.83% (Exact Word Match)
  CER       : 0.2240
  WER       : 0.4517
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
Epoch 41/50:  20% 437/2152 [00:32<02:03, 13.86it/s, loss=0.762]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 41/50: 100% 2152/2152 [02:39<00:00, 13.52it/s, loss=1.2]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'little'
Label: 'little'
----------
Pred : 'Trs.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 41/50 Summary:
  Train Loss: 0.9721
  Val Loss  : 0.7018
  Val Acc   : 55.61% (Exact Word Match)
  CER       : 0.2148
  WER       : 0.4439
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 42/50:  26% 561/2152 [00:42<02:09, 12.31it/s, loss=0.571]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 42/50: 100% 2152/2152 [02:39<00:00, 13.49it/s, loss=0.544]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'fittle'
Label: 'little'
----------
Pred : 'Pig'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 42/50 Summary:
  Train Loss: 0.9584
  Val Loss  : 0.7466
  Val Acc   : 54.57% (Exact Word Match)
  CER       : 0.2305
  WER       : 0.4543
Epoch 43/50:  18% 389/2152 [00:29<02:07, 13.87it/s, loss=0.535]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 43/50: 100% 2152/2152 [02:39<00:00, 13.47it/s, loss=0.792]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'litle'
Label: 'little'
----------
Pred : 'Tig.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 43/50 Summary:
  Train Loss: 0.9530
  Val Loss  : 0.6678
  Val Acc   : 56.14% (Exact Word Match)
  CER       : 0.2096
  WER       : 0.4386
  -> Saved best model (by accuracy) to ./saved_models/best_model_acc.pth
  -> Saved best model (by loss) to ./saved_models/best_model_loss.pth
Epoch 44/50:  64% 1376/2152 [01:43<00:54, 14.12it/s, loss=0.727]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 44/50: 100% 2152/2152 [02:39<00:00, 13.45it/s, loss=1.03]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'little'
Label: 'little'
----------
Pred : 'Tig.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 44/50 Summary:
  Train Loss: 0.9460
  Val Loss  : 0.7133
  Val Acc   : 55.61% (Exact Word Match)
  CER       : 0.2213
  WER       : 0.4439
Epoch 45/50:  26% 565/2152 [00:42<01:54, 13.83it/s, loss=1.4]Error preprocessing image ./data/words/a01/a01-117/a01-117-05-02.png: cannot identify image file './data/words/a01/a01-117/a01-117-05-02.png'
Warning: Could not preprocess image ./data/words/a01/a01-117/a01-117-05-02.png. Skipping.
Epoch 45/50: 100% 2152/2152 [02:39<00:00, 13.48it/s, loss=0.415]
                                               
--- Validation Examples ---
Pred : ','
Label: ')'
----------
Pred : 'liltle'
Label: 'little'
----------
Pred : 'Tig.'
Label: 'Fig.'
----------
Pred : '.'
Label: '.'
----------
Pred : 'The'
Label: 'The'
----------

Epoch 45/50 Summary:
  Train Loss: 0.9494
  Val Loss  : 0.7711
  Val Acc   : 52.48% (Exact Word Match)
  CER       : 0.2312
  WER       : 0.4752
Epoch 46/50:  32% 688/2152 [00:51<01:44, 14.00it/s, loss=1.1]
"""

# Lists to store the extracted data
epochs = []
train_losses = []
val_losses = []
val_accs = []
cers = []
wers = []

# Regex to find the summary block for each epoch
summary_pattern = re.compile(r"Epoch (\d+)/\d+ Summary:\s*\n"
                             r"\s*Train Loss: ([\d.]+)\s*\n"
                             r"\s*Val Loss\s*: ([\d.]+)\s*\n"
                             r"\s*Val Acc\s*\s*: ([\d.]+)%\s*\(Exact Word Match\)\s*\n"
                             r"\s*CER\s*\s*: ([\d.]+)\s*\n"
                             r"\s*WER\s*\s*: ([\d.]+)")

# Find all summary blocks in the training log
matches = summary_pattern.finditer(training_log)

# Extract data from each match
for match in matches:
    epoch = int(match.group(1))
    train_loss = float(match.group(2))
    val_loss = float(match.group(3))
    val_acc = float(match.group(4))
    cer = float(match.group(5))
    wer = float(match.group(6))

    epochs.append(epoch)
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_accs.append(val_acc)
    cers.append(cer)
    wers.append(wer)

# --- Plotting the metrics ---

plt.figure(figsize=(12, 8)) # Adjust figure size for better readability

# Plot Loss
plt.plot(epochs, train_losses, label='Train Loss')
plt.plot(epochs, val_losses, label='Val Loss')

# Plot Accuracy (scaled to be on a similar range as loss for combined plot, or plot separately)
# We will plot accuracy on a secondary y-axis for clarity
# plt.plot(epochs, val_accs, label='Val Accuracy (%)') # Option 1: Plot on primary axis

# Plot CER and WER
plt.plot(epochs, cers, label='Validation CER')
plt.plot(epochs, wers, label='Validation WER')


# Add labels and title
plt.xlabel('Epoch')
plt.ylabel('Metric Value')
plt.title('Training and Validation Metrics Over Epochs')
plt.legend()
plt.grid(True)

# Create a secondary y-axis for Accuracy
ax2 = plt.gca().twinx()
ax2.plot(epochs, val_accs, color='green', linestyle='--', label='Validation Accuracy (%)')
ax2.set_ylabel('Accuracy (%)', color='green')
ax2.tick_params(axis='y', labelcolor='green')
ax2.legend(loc='upper right') # Adjust legend location if needed

# Show the plot
plt.show()

