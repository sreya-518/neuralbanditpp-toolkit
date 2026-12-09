# Implementation conventions

NeuralBandit1 implements Section 3 / Algorithm 1 of [Allesiardo et al. (2014)](https://arxiv.org/html/1409.8191v1): independent one-hidden-layer sigmoid networks, a sigmoid scalar output, uniform epsilon exploration, and selected-action inverse-propensity SGD. Squared loss uses the explicit convention `0.5 * (prediction - reward)**2`.

The stated `d*C+C` connection count motivates omitting bias parameters. Weights are initialized independently and uniformly within `(-0.5, 0.5)` with NumPy PCG64. Equal predictions choose the first action index; the paper leaves tie-breaking unspecified. Stable sigmoid evaluation changes neither the intended activation nor its gradient. No clipping, momentum, weight decay, or alternate optimizer is used. The public API permits epsilon in `[0,1]`; the paper's Algorithm 1 specifies `[0,0.5]`. An experiment claiming those settings should stay within the paper's range.

Equation (1) uses the greedy arm in its indicator, while Algorithm 1 samples an arm and then uses inconsistent notation. We interpret that indicator as the **sampled action**, because only its reward is observed. The supplied selection propensity scales its gradient. Both layer gradients use weights from before the update.

LinUCB follows the disjoint ridge model with identity regularization in [Li et al., Algorithm 1](https://arxiv.org/html/1003.0146v2). Sherman-Morrison updates the inverse; only the selected action's regression changes. Its update does not use inverse propensity. Ties choose the first action. Negative variance caused by floating-point roundoff is floored at zero before a square root.

For frozen evaluation, `explore=False` removes NeuralBandit1's epsilon and LinUCB's uncertainty bonus; callers must also refrain from updates. Fixed and random mixture distributions remain unchanged. Probability queries do not advance random state. `state_dict()` returns detached arrays, scalar settings, and the RNG state serialized as JSON. Unit checks exercise gradients, action isolation, propensity scaling, probabilities, simple contextual learning, and equivalence to batch ridge regression without using project data.
