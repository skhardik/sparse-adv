# Sparsity Considerations

How we make sparse models for the project, why we chose this approach, and the decisions we still need to make before we train the 24 sparse models.

> **Citations.** The references at the end are listed from memory. Check each one (authors, title, venue, year) against the actual paper before any of them goes into the final report.

---

## 1. What we are measuring

We want to know whether **weight sparsity** changes how easily a CIFAR-10 classifier is fooled by an **adversarial patch** [Brown 2017; Karmon 2018]. We'll answer that with a controlled grid:

| Factor | Values |
|---|---|
| Architecture | ResNet-18 [He 2016], DenseNet-121 [Huang 2017] (CIFAR variants, huyvnphan checkpoints) |
| Sparsity method | `l1` (unstructured), `filter` (structured, output filters), `channel` (structured, input channels) |
| Sparsity level | 20, 40, 60, 80 % |
| Baseline | Dense pretrained model (ResNet-18 93.07 %, DenseNet-121 94.06 % clean accuracy) |

That makes 2 × (3 × 4 + 1) = 26 models. Earlier papers have found that pruning can either help or hurt adversarial robustness, depending on the method, the sparsity level and how the model was trained [Guo 2018; Ye 2019; Sehwag 2020]. That disagreement is the reason to compare *granularities* (unstructured vs. structured) and *levels* side by side, holding the architecture fixed.

## 2. The approach

Every sparse model comes out of the same three-stage pipeline (`scripts/train_sparse.py`):

1. **Penalty fine-tune** (default 25 epochs). Start from the dense checkpoint and add a sparsity-inducing penalty to the cross-entropy loss:
   - `l1`: λ · Σ |w|, the lasso [Tibshirani 1996], applied to individual weights.
   - `filter`: λ · Σ_f ‖W_f‖₂, a group lasso [Yuan & Lin 2006] where each group is one output filter (all weights producing one output channel) [Wen 2016].
   - `channel`: λ · Σ_c ‖W_{:,c}‖₂, a group lasso where each group is one input channel across all filters of the layer [Wen 2016; He 2017].
2. **Magnitude prune to the exact target.** In each prunable layer, zero the fraction *s* of weights (`l1`) or groups (`filter`/`channel`) with the smallest magnitude (|w| or group L2 norm). The sparsity level is set by this threshold, not by λ.
3. **Masked fine-tune** (default 10 epochs). Keep training with the mask fixed, and re-apply it after every optimizer step so pruned weights stay exactly zero.

The result is saved as a plain `state_dict`. Pruned weights are exactly 0, so the mask can be rebuilt on load with `param != 0`.

## 3. Why we chose this approach

### 3.1 Start from a pretrained dense model and use prune → fine-tune
Training a dense model, removing low-magnitude weights and then retraining is the standard magnitude-pruning recipe [Han 2015; Han 2016]. It is still a strong baseline: in a large comparison it was competitive with more elaborate methods, though results were mixed (variational dropout was on par or better on ResNet-50 until magnitude pruning got a tuned schedule) [Gale 2019]. Starting from the shared dense checkpoints also means every sparse model descends from the same dense parent, so the dense baseline is a true "0 % sparsity" point on the same curve.

### 3.2 Add a sparsity penalty before pruning
Pruning a dense model in one shot at 60–80 % costs a lot of accuracy, because many of the removed weights still matter. A lasso / group-lasso penalty shrinks unimportant weights or groups toward zero during training, so the later cut removes less [Wen 2016; Liu 2017; Scardapane 2017]. For the structured methods this matters more: group lasso drives whole filters or channels toward zero together, and those are exactly the units the structured cut removes [Wen 2016].

### 3.3 Set the level with a magnitude threshold, not with λ
L1 and group lasso almost never produce *exact* zeros under SGD, and the sparsity you get from a given λ is hard to predict and differs between architectures. If we tuned λ until each model happened to hit 20/40/60/80 %, every grid point would have a different penalty strength, which mixes "how sparse" with "how hard we regularized". Fixing λ per method and setting the level with a magnitude threshold gives exact, reproducible sparsity levels. That is also how most pruning papers report results, at matched sparsity [Blalock 2020; Hoefler 2021].

### 3.4 Prune the same fraction in every layer
A uniform per-layer fraction is the simplest allocation and the easiest to explain. It also guarantees no layer gets pruned to nothing, which a global threshold can do to narrow layers. Uniform allocation, with the first layer left dense, is the standard "Uniform" baseline in pruning papers [Gale 2019; Kuznedelev 2023], and Gale et al.'s magnitude pruning "uniformly remove[s] the same fraction of weights for each layer". Non-uniform schemes such as ERK [Evci 2020] or LAMP [Lee 2021] get better accuracy at high sparsity [Lee 2021; Vysogorets 2023], with the gap largest at extreme sparsity (≥ 90 %), but for this project we care more about a controlled comparison than about the best possible accuracy. See open question Q6.

### 3.5 Compare three granularities
Unstructured, filter-level and channel-level pruning remove very different things: scattered connections vs. whole feature detectors vs. whole input features. Mao et al. [2017] show that granularity changes how much accuracy survives at a given sparsity. It is plausible that granularity also changes how much an attacker can do with a localized patch, and that is what our grid is built to test.

### 3.6 Fine-tune with the mask fixed
Fine-tuning after pruning recovers much of the lost accuracy [Han 2015; Li 2017]. (Liu et al. [2019] add a caveat: for structured pruning, training the pruned architecture from scratch can match or beat fine-tuning. We fine-tune anyway, because we want every sparse model to descend from the same dense parent.) We re-apply the mask after every step because with momentum and weight decay a pruned weight would otherwise drift back to a nonzero value.

### 3.7 Architecture constraints
- **ResNet-18.** Every block's output is added to its input (residual connection), so `conv2`'s output channels and the downsample (shortcut) channels are tied across a whole stage. Pruning a filter there would have to happen in every block of the stage at once. Li et al. [2017] handle this by pruning only the *first* conv of each residual block, and we do the same: `filter` and `channel` touch only `conv1` in each BasicBlock. Unstructured `l1` has no such coupling and can touch every conv.
- **DenseNet-121.** Each layer's new features are concatenated onto everything before it, so one layer's output channel is an input channel to every later layer in the block. Physically removing channels would mean rewriting every later layer, so we *mask* (zero) instead of removing. Network Slimming [Liu 2017] likewise uses a "channel selection layer to mask out insignificant channels" for ResNet and DenseNet.

### 3.8 Report clean accuracy with every robustness number
Pruned models are less accurate, and the accuracy they lose is concentrated on certain examples [Hooker 2019]. A less accurate model can look "more robust" or "less robust" just because it is being attacked on a different set of images. We therefore report clean accuracy next to every ASR, as recommended for robustness evaluations [Carlini 2019].

---

## 4. Facts about our two models

These numbers come from running `build_model` on the repo's model definitions. They count conv weights only, which is the sparsity denominator in the spec.

**ResNet-18**: 11,159,232 conv weights (final linear layer: 5,120)

| Conv group | Weights | Share of conv weights |
|---|---|---|
| Stem conv | 1,728 | 0.02 % |
| Block `conv1` (prunable for `filter`/`channel`) | 4,718,592 | **42.3 %** |
| Block `conv2` | 6,266,880 | 56.2 % |
| Downsample 1×1 shortcuts | 172,032 | 1.5 % |

**DenseNet-121**: 6,862,528 conv weights (final linear layer: 10,240)

| Conv group | Weights | Share |
|---|---|---|
| Stem conv | 1,728 | 0.03 % |
| Dense-layer `conv1` (1×1 bottleneck) | 4,034,560 | 58.8 % |
| Dense-layer `conv2` (3×3, growth) | 2,138,112 | 31.2 % |
| Transition 1×1 convs | 688,128 | 10.0 % |

Both architectures use pre-activation BatchNorm on concatenated inputs (DenseNet) or BN after each conv (ResNet). That matters for Q4.

---

## 4b. Decisions made so far (2026-12-05)

These override the open questions below where they overlap.

- **Prunable layers (Q1, Q2).** All three methods prune every conv layer except the stem, on both architectures. This includes ResNet block `conv2` and the downsample convs for `filter` and `channel`, not just `conv1`. *Why:* we zero weights rather than delete them, so the residual-coupling problem in §3.7 doesn't apply (tensor shapes never change). Covering the same layers with every method means a sparsity label like "60" means the same share of conv weights for `l1`, `filter` and `channel`, which removes the Q1 confound.
- **Stem stays dense.** *Why:* it is tiny (1,728 weights, under 0.03 %), structured pruning would remove whole colour channels (it has only 3 inputs), keeping the first layer dense is standard practice, and it keeps the layer where the patch enters identical across all models.
- **Mask, don't delete.** Pruned weights are set to exactly 0 and kept in the model. Model shape and checkpoint size don't change, and there is no speed-up. We study robustness, not efficiency.
- **BatchNorm after a pruned filter (Q4).** For `filter` pruning, also zero the γ and β entries of the BN that normalizes that output channel, and keep them in the mask. On DenseNet this means the matching entries in every later BN that sees the channel (`norm2` for `conv1`; later layers' `norm1`, transition `norm` or `norm5` for `conv2`). `channel` pruning needs no BN change. *Why:* otherwise BN turns a zeroed channel into a constant β, so a "pruned" feature would still send a signal forward.
- **`filter` / `channel` on DenseNet (Q3).** Each method is defined on one layer's own weight tensor `[out, in, k, k]`: `filter` zeroes `W[o, :, :, :]`, `channel` zeroes `W[:, i, :, :]`. No coordination across layers. *Why:* DenseNet concatenates every layer's output onto the input of every later layer, so "the same channel" appears in many layers. Coordinating across all of them would be complex and would blur the two methods together. Defining each method on a single layer keeps both simple to implement and explain, and it leaves a real difference between them: `filter` removes a feature for every later layer, while `channel` only cuts one layer's connection to an earlier feature. That difference is part of what we compare, and the report should state it.
- **Group-lasso scaling (Q5).** Scale each group's norm by √(group size) [Yuan & Lin 2006] and **sum** over all groups in all prunable layers (`l1` is the plain sum of |w|). *Why:* summing over groups is the standard form of group lasso [Yuan & Lin 2006] and of the layer-wise group lasso in [Wen 2016]; the "average over groups" idea in Q5 below had no source and is dropped. Our own reasoning (not from a paper): the gradient of √n·‖W_g‖ always has length √n, so the root-mean-square pull on each weight is exactly λ for any group size, the same as `l1`. This makes the penalty's direct push equal across methods and layers, but its effect still depends on the loss gradients, so λ is still chosen per (arch, method) (Q7).
- **Same fraction in every layer (Q6).** Confirmed. This matches the "Uniform" baseline in the pruning literature: "every layer is pruned exactly to the target sparsity, except for the first and last layer, which are left dense" [Kuznedelev 2023; also Gale 2019, Lee 2021]. Our stem and final linear layer stay dense, so it matches exactly. Known cost: uniform is usually the least accurate allocation at high sparsity [Lee 2021; Vysogorets 2023].
- **Dense fine-tuned control (Q9).** Add one per architecture: the same schedule with λ = 0 and no pruning.
- **Reuse the penalty phase (Q8).** Run the penalty phase once per (arch, method), save it, then branch into the four sparsity levels for pruning and masked fine-tuning. *Why:* the penalty phase doesn't depend on the target level, so this halves training and gives the four levels a shared parent.
- **No accuracy threshold (Q11).** Every model is trained, reported and analyzed. No model is excluded. Instead: ASR is computed only over test images the model classifies correctly when clean, clean accuracy is reported next to every ASR, and we plot ASR against clean accuracy. *Why:* this lets readers see whether an ASR change is about sparsity or just a weaker model, and it avoids deciding what to exclude after seeing the results.
- **Training recipe reference (Q10, in progress).** The huyvnphan checkpoints were trained (per their `train.py`/`module.py` defaults) with SGD, Nesterov momentum 0.9, LR 1e-2, weight decay 1e-2 on all parameters, batch 256, 100 epochs, and warmup (30 % of steps) + cosine decay to ~0. We keep their optimizer, momentum and weight decay, but fine-tune at a peak LR of **1e-3** (1-epoch warmup, then cosine to 0). A test showed their peak LR of 1e-2 knocks the converged model off its minimum within a few steps (loss 0.1 → 1.4, train accuracy ~40 %), while 1e-3 is stable; 1e-3 is also the fine-tuning LR in [Li 2017]. Epoch counts will come from a pilot run, fixed for all models, with the final-epoch result reported (no per-model early stopping).

## 5. Open questions

Each question gives what is undecided, why it matters and a recommendation. Q1–Q5 change what the trained models *are*, so they need answers before training starts. The rest can be settled during training or analysis.

### Q1. What does the sparsity label mean for structured ResNet models? *(blocks training)*
**Issue.** `filter` and `channel` prune only the `conv1` layers on ResNet-18, and those hold 42.3 % of conv weights. So `resnet18_filter_60` has 60 % of `conv1` weights zeroed but only **≈ 25 % of all conv weights** zeroed. `resnet18_l1_60` has 60 % of *all* conv weights zeroed.

| Label | `l1`, share of all conv weights zeroed | `filter`/`channel`, share of all conv weights zeroed |
|---|---|---|
| 20 | 20 % | 8.5 % |
| 40 | 40 % | 16.9 % |
| 60 | 60 % | 25.4 % |
| 80 | 80 % | 33.8 % |

**Why it matters.** If we plot ASR against the label, unstructured and structured ResNet models at the "same" level differ in real sparsity by up to 2.4×. Any difference between methods could then come from the amount of sparsity rather than its structure. DenseNet doesn't have this problem if structured pruning covers all its convs (see Q2).

**Options.**
- (a) Label = fraction of the method's prunable layers (as currently specified). Always report both numbers and plot against true conv-weight sparsity.
- (b) Label = fraction of *all* conv weights. Structured ResNet would then need 47 % / 95 % / 142 % / 189 % of `conv1`, which is impossible above roughly 40 %.
- (c) Also restrict `l1` on ResNet to `conv1` only, so all three methods share one prunable set. This gives a clean method comparison, but `l1` then covers only part of the network.

**Recommendation.** Use (a), and have `measure.py` report both "sparsity of prunable layers" and "sparsity of all conv layers". If compute allows, add (c) as a small control (`l1` on `conv1` only, at 2 levels) so we can separate granularity from coverage.

### Q2. Which layers are prunable? *(blocks training)*
**Issue.** The spec says "prunable conv layers" but doesn't list them per method and architecture. Open cases:
- **Stem conv** (3→64, 1,728 weights). It sees raw pixels, so it is where a patch first enters the network. Gale et al. [2019] found ResNet-50 models with a pruned first layer trained unstably at 98 % sparsity while models with a dense first layer did not, and they recommend leaving the first layer dense (a heuristic, not an isolated accuracy ablation). It's tiny, so excluding it barely changes the totals.
- **ResNet downsample shortcuts** (1.5 % of weights). They are included in `l1` "all convs", but they are coupled to the residual stream like `conv2`.
- **DenseNet:** whether `filter`/`channel` apply to the bottleneck `conv1`, the growth `conv2`, the transition convs, or all three.
- The final linear layer is already excluded.

**Recommendation.** Exclude the stem conv from every method. Include shortcuts for `l1` only. On DenseNet, apply all three methods to every dense-layer `conv1`, `conv2` and the transition convs. Write the exact list into `sparsity/masks.py` as one function, so `penalties.py`, `masks.py` and `measure.py` all use the same set.

### Q3. How exactly are `filter` and `channel` defined on DenseNet? *(blocks training)*
**Issue.** Because of concatenation, zeroing input channel *c* in one layer and zeroing the filter that *produces* channel *c* in an earlier layer are different operations. The first cuts one connection; the second removes that feature for every later layer. The two methods overlap but aren't the same.

**Recommendation.** Define both per layer, purely in terms of that layer's own weight tensor of shape `[out, in, k, k]`. `filter` zeroes `W[o, :, :, :]` for some `o`; `channel` zeroes `W[:, i, :, :]` for some `i`. Write in the docstrings and the report that, on DenseNet, `channel` pruning removes *connections* to earlier features, while `filter` pruning removes the features themselves. Don't try to coordinate pruning across layers.

### Q4. Should pruning a filter also zero the BatchNorm after it? *(blocks training)*
**Issue.** Zeroing a filter does not make its output channel zero. The next BatchNorm maps an all-zero channel to its bias β, and after ReLU that is a nonzero constant feature map feeding the next conv. It acts like an extra bias, and at image borders zero padding makes it position-dependent. Our "filter-pruned" channels would therefore still carry a (constant) signal. Network Slimming [Liu 2017] avoids this by putting the penalty on the BN scale γ and removing pruned channels with "all their incoming and outgoing connections".
- ResNet: zeroed `conv1` filter → `bn1` → ReLU(β) → `conv2`.
- DenseNet: zeroed `conv1` filter → `norm2` → `conv2`. A zeroed `conv2` filter enters the concatenation as 0, and each later layer's `norm1` turns it into its own β.

**Options.** (a) Leave BN alone. It's simplest, but the channel isn't truly removed. (b) For `filter` pruning, also zero γ and β of the BN that directly follows the conv (ResNet `bn1`, DenseNet `norm2`), and keep them in the mask so they stay zero. The channel is then actually dead. In DenseNet, the per-layer `norm1` that later layers apply to a pruned `conv2` output is shared with live channels, so we'd mask only the matching entries.

**Recommendation.** Use (b) for the BN that immediately follows each filter-pruned conv. Report sparsity over conv weights only, as already specified. Masking the BN entries doesn't change that number, and it makes `filter` pruning actually remove features.

### Q5. Should group-lasso terms be scaled by group size? *(blocks training)*
**Issue.** The standard group lasso weights each group's norm by √(group size) [Yuan & Lin 2006], so that big groups don't get a smaller penalty per weight than small ones. Our group sizes vary a lot. A ResNet-18 `conv1` filter has 576–2,304 weights depending on the stage, and channel groups have a different size again. Without scaling, one λ means very different pressure in different layers. Scaling also matters for comparing methods. Raw sums over 11M weights (`l1`) or a few thousand groups (`filter`) have very different magnitudes, so a λ chosen for one method says nothing about another.

**Recommendation.** Scale each group's norm by √(group size). Also divide each method's total penalty by the number of groups (or weights) it sums over, so λ is roughly comparable across methods and architectures. Record the exact formula in `penalties.py`.

### Q6. Same fraction in every layer, or one global threshold?
**Issue.** The spec says per-layer uniform (§3.4). At 80 % this costs accuracy, because small layers that carry a lot of information get cut as hard as big redundant ones [Gale 2019; Evci 2020]. DenseNet, with its thin 3×3 growth convs (32 output channels), is most at risk.

**Recommendation.** Keep per-layer uniform pruning for the main grid. If an 80 % structured model drops below a usable accuracy (see Q11), report it and leave it in the grid as a data point rather than switching allocation for that one model. Switching would bring back the confound that §3.3 avoids.

### Q7. How is λ chosen, and with what criterion?
**Issue.** "Chosen once per method from a short test run" doesn't say what makes a λ good. Too small, and the penalty does nothing before the magnitude cut (we end up with plain one-shot pruning). Too large, and accuracy drops during the penalty phase.

**Recommendation.** For each (arch, method), try 3–4 values of λ spaced by factors of 10 for a few epochs. Pick the largest λ whose penalty-phase clean accuracy stays within about 1 percentage point of dense. Report the chosen λ values and the selection rule. Pick λ per *architecture* as well as per method, since penalty magnitudes differ (Q5).

### Q8. Run the penalty phase once per (arch, method) and reuse it across levels *(compute)*
**Issue.** λ doesn't depend on the sparsity level, and the penalty phase (stage 1) runs before pruning. So stage 1 is identical for all four levels of a given (arch, method). The plan as written repeats it 24 times.

**Recommendation.** Run stage 1 **6 times** (2 archs × 3 methods), save each checkpoint, then branch into the 4 levels for stages 2–3. That roughly halves the training budget (25 + 4×10 = 65 epochs per (arch, method) instead of 4×35 = 140). It also makes the four levels a cleaner comparison, because they share one parent. `train_sparse.py` needs a `--from-penalty <ckpt>` option, or a mode that writes out all levels in one run.

### Q9. Matched-training control: is it sparsity, or extra training?
**Issue.** Each sparse model gets about 35 more epochs of training (with a penalty and a different learning rate) than the dense baseline. Extra fine-tuning alone can change robustness. Without a control, any ASR difference between dense and sparse could come from that training rather than the sparsity.

**Recommendation.** Add a **dense fine-tuned control** per architecture: the same schedule with λ = 0 and no pruning. That's 2 extra models. Keep the original pretrained dense checkpoint as well.

### Q10. Optimizer details that interact with the penalty
Settle these once and write them down:
- **Weight decay** is already an L2 penalty on every weight and pulls in the same direction as our penalties. Use the same weight decay in every run (including the Q9 control). Exclude BN parameters from weight decay, as is standard.
- **Optimizer and LR schedule:** SGD with momentum 0.9 and cosine decay, with LRs well below the original training LR because we're fine-tuning. Use the same schedule for all methods.
- **Masking:** apply the mask after each `optimizer.step()`, as specified. Also mask gradients before the step so momentum buffers don't build up on pruned weights. That's cheap and makes "pruned stays pruned" hold even if someone forgets the post-step mask.
- **Mixed precision:** autocast keeps master weights in fp32, so exact zeros survive. `measure.py` should still check that sparsity after loading equals the target, as a guard.

### Q11. Minimum acceptable clean accuracy
**Issue.** Some 80 % structured models (especially DenseNet) may lose a lot of accuracy. A model at, say, 60 % accuracy is a different classifier, and its ASR isn't comparable to the others.

**Recommendation.** Before training, agree on a threshold (for example, within 10 percentage points of dense). Models under it stay in the grid and get trained and reported, but they are flagged in every table and plot, and conclusions are drawn from the models above it. Optionally, give models under the threshold extra masked fine-tuning epochs, and report that you did.

### Q12. Fixed sparsity, FLOPs, or parameters: what do we hold constant across methods?
**Issue.** At the same sparsity, structured pruning removes compute (FLOPs) that unstructured pruning doesn't. The spec compares methods at matched *weight sparsity*. Reviewers may ask about matched FLOPs.

**Recommendation.** Keep matched weight sparsity as the main axis (§3.3), and have `measure.py` also report the share of FLOPs removed, so FLOPs-based plots are possible without retraining.

### Q13. Seeds and variance
**Issue.** One run per configuration can't tell a real ASR effect from noise. Both training and the patch attack are random.

**Recommendation.** At minimum, run the attack with several random patch initializations per model and report mean ± std. If compute allows, retrain one row of the grid (for example ResNet-18, all methods, 60 %) with 3 seeds to estimate training-seed variance, and treat ASR differences smaller than that as not significant. Thanks to Q8, retraining only needs stages 2–3.

### Q14. Things the attack design will need from these models (for the `attacks/` work)
These aren't sparsity decisions, but the sparsity pipeline has to support them:
- **ASR definition:** compute it only over test images the model classifies correctly when clean, so less accurate models aren't credited with "successes" they never had to earn [Carlini 2019]. Report clean accuracy alongside it (§3.8).
- **Inputs:** the patch is optimized in [0, 1] pixel space, *before* normalization. `config.CIFAR10_MEAN/STD` must therefore be applied inside the model wrapper, not in the data loader.
- **Matched attack budget:** use the same patch size, location policy, iteration count and targeted/untargeted setting for all 26 (or 28, with Q9) models.

---

## 6. Summary of recommended decisions

| # | Decision | Recommendation |
|---|---|---|
| Q1 | Sparsity label for structured ResNet | Fraction of prunable layers; also report sparsity over all convs; optional `l1`-on-`conv1` control |
| Q2 | Prunable layers | Exclude stem; shortcuts `l1` only; all DenseNet convs; one shared definition in code |
| Q3 | DenseNet `filter` / `channel` | Defined per layer on that layer's weight tensor; document the difference |
| Q4 | BN after pruned filters | Also zero the following BN's γ/β |
| Q5 | Group-lasso scaling | √(group size), averaged over groups |
| Q6 | Layer allocation | Uniform per layer |
| Q7 | Choosing λ | Largest λ within ~1 pt of dense accuracy, per (arch, method) |
| Q8 | Reusing penalty phase | 6 penalty runs, branch into levels |
| Q9 | Training control | Add dense fine-tuned model per arch |
| Q10 | Optimizer | Shared SGD + cosine, fixed WD, mask grads and weights |
| Q11 | Accuracy floor | Agree on it up front; flag models below it |
| Q12 | Matched axis | Weight sparsity; also log FLOPs |
| Q13 | Variance | Several patch restarts; 3 seeds on one row if affordable |
| Q14 | Attack interface | ASR over correctly classified images; normalize inside model |

---

## References

- **[Blalock 2020]** D. Blalock, J. J. Gonzalez Ortiz, J. Frankle, J. Guttag. *What is the State of Neural Network Pruning?* MLSys 2020.
- **[Brown 2017]** T. B. Brown, D. Mané, A. Roy, M. Abadi, J. Gilmer. *Adversarial Patch.* arXiv:1712.09665, 2017.
- **[Carlini 2019]** N. Carlini, A. Athalye, N. Papernot, W. Brendel, J. Rauber, D. Tsipras, I. Goodfellow, A. Madry, A. Kurakin. *On Evaluating Adversarial Robustness.* arXiv:1902.06705, 2019.
- **[Evci 2020]** U. Evci, T. Gale, J. Menick, P. S. Castro, E. Elsen. *Rigging the Lottery: Making All Tickets Winners.* ICML 2020.
- **[Kuznedelev 2023]** D. Kuznedelev, E. Kurtic, E. Iofinova, E. Frantar, A. Peste, D. Alistarh. *Accurate Neural Network Pruning Requires Rethinking Sparse Optimization.* arXiv:2308.02060, 2023.
- **[Lee 2021]** J. Lee, S. Park, S. Mo, S. Ahn, J. Shin. *Layer-adaptive Sparsity for the Magnitude-based Pruning.* ICLR 2021 (arXiv:2010.07611).
- **[Vysogorets 2023]** A. Vysogorets, J. Kempe. *Connectivity Matters: Neural Network Pruning Through the Lens of Effective Sparsity.* arXiv:2107.02306 (JMLR version, venue not verified).
- **[Gale 2019]** T. Gale, E. Elsen, S. Hooker. *The State of Sparsity in Deep Neural Networks.* arXiv:1902.09574, 2019.
- **[Guo 2018]** Y. Guo, C. Zhang, C. Zhang, Y. Chen. *Sparse DNNs with Improved Adversarial Robustness.* NeurIPS 2018.
- **[Han 2015]** S. Han, J. Pool, J. Tran, W. J. Dally. *Learning both Weights and Connections for Efficient Neural Networks.* NeurIPS 2015.
- **[Han 2016]** S. Han, H. Mao, W. J. Dally. *Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding.* ICLR 2016.
- **[He 2016]** K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- **[He 2017]** Y. He, X. Zhang, J. Sun. *Channel Pruning for Accelerating Very Deep Neural Networks.* ICCV 2017.
- **[Hoefler 2021]** T. Hoefler, D. Alistarh, T. Ben-Nun, N. Dryden, A. Peste. *Sparsity in Deep Learning: Pruning and Growth for Efficient Inference and Training in Neural Networks.* JMLR 22, 2021.
- **[Hooker 2019]** S. Hooker, A. Courville, G. Clark, Y. Dauphin, A. Frome. *What Do Compressed Deep Neural Networks Forget?* arXiv:1911.05248, 2019.
- **[Huang 2017]** G. Huang, Z. Liu, L. van der Maaten, K. Q. Weinberger. *Densely Connected Convolutional Networks.* CVPR 2017.
- **[Karmon 2018]** D. Karmon, D. Zoran, Y. Goldberg. *LaVAN: Localized and Visible Adversarial Noise.* ICML 2018.
- **[Li 2017]** H. Li, A. Kadav, I. Durdanovic, H. Samet, H. P. Graf. *Pruning Filters for Efficient ConvNets.* ICLR 2017.
- **[Liu 2017]** Z. Liu, J. Li, Z. Shen, G. Huang, S. Yan, C. Zhang. *Learning Efficient Convolutional Networks through Network Slimming.* ICCV 2017.
- **[Liu 2019]** Z. Liu, M. Sun, T. Zhou, G. Huang, T. Darrell. *Rethinking the Value of Network Pruning.* ICLR 2019.
- **[Mao 2017]** H. Mao, S. Han, J. Pool, W. Li, X. Liu, Y. Wang, W. J. Dally. *Exploring the Granularity of Sparsity in Convolutional Neural Networks.* CVPR Workshops 2017.
- **[Scardapane 2017]** S. Scardapane, D. Comminiello, A. Hussain, A. Uncini. *Group Sparse Regularization for Deep Neural Networks.* Neurocomputing 241, 2017.
- **[Sehwag 2020]** V. Sehwag, S. Wang, P. Mittal, S. Jana. *HYDRA: Pruning Adversarially Robust Neural Networks.* NeurIPS 2020.
- **[Tibshirani 1996]** R. Tibshirani. *Regression Shrinkage and Selection via the Lasso.* JRSS Series B 58(1), 1996.
- **[Wen 2016]** W. Wen, C. Wu, Y. Wang, Y. Chen, H. Li. *Learning Structured Sparsity in Deep Neural Networks.* NeurIPS 2016.
- **[Ye 2019]** S. Ye, K. Xu, S. Liu, H. Cheng, J.-H. Lambrecht, H. Zhang, A. Zhou, K. Ma, Y. Wang, X. Lin. *Adversarial Robustness vs. Model Compression, or Both?* ICCV 2019.
