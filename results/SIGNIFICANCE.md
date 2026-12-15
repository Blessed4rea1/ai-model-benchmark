# Statistical significance (paired McNemar, Holm-corrected, alpha = 0.05)

## breast_cancer
| A vs B | acc diff (95% CI) | p (Holm) | significant |
|---|---|---|---|
| grad_boost vs random_forest | +0.014 (-0.021, +0.049) | 1.0000 | no |
| logreg vs random_forest | +0.014 (-0.021, +0.056) | 1.0000 | no |
| grad_boost vs knn | +0.007 (-0.035, +0.049) | 1.0000 | no |
| grad_boost vs logreg | +0.000 (-0.035, +0.035) | 1.0000 | no |
| grad_boost vs mlp | +0.007 (-0.028, +0.042) | 1.0000 | no |
| knn vs logreg | -0.007 (-0.042, +0.028) | 1.0000 | no |
| knn vs mlp | +0.000 (-0.035, +0.035) | 1.0000 | no |
| knn vs random_forest | +0.007 (-0.028, +0.035) | 1.0000 | no |
| logreg vs mlp | +0.007 (-0.014, +0.035) | 1.0000 | no |
| mlp vs random_forest | +0.007 (-0.028, +0.042) | 1.0000 | no |

## digits
| A vs B | acc diff (95% CI) | p (Holm) | significant |
|---|---|---|---|
| mlp vs random_forest | -0.022 (-0.040, -0.007) | 0.2127 | no |
| grad_boost vs random_forest | -0.022 (-0.040, -0.004) | 0.2780 | no |
| logreg vs random_forest | -0.018 (-0.036, -0.002) | 0.6145 | no |
| knn vs random_forest | -0.013 (-0.031, +0.004) | 1.0000 | no |
| knn vs mlp | +0.009 (-0.007, +0.024) | 1.0000 | no |
| grad_boost vs knn | -0.009 (-0.029, +0.011) | 1.0000 | no |
| logreg vs mlp | +0.004 (-0.011, +0.020) | 1.0000 | no |
| grad_boost vs logreg | -0.004 (-0.024, +0.016) | 1.0000 | no |
| knn vs logreg | +0.004 (-0.016, +0.022) | 1.0000 | no |
| grad_boost vs mlp | +0.000 (-0.020, +0.020) | 1.0000 | no |

## iris
| A vs B | acc diff (95% CI) | p (Holm) | significant |
|---|---|---|---|
| mlp vs random_forest | +0.053 (+0.000, +0.132) | 1.0000 | no |
| grad_boost vs knn | +0.000 (-0.079, +0.079) | 1.0000 | no |
| grad_boost vs logreg | +0.000 (-0.079, +0.079) | 1.0000 | no |
| grad_boost vs mlp | -0.026 (-0.079, +0.000) | 1.0000 | no |
| grad_boost vs random_forest | +0.026 (+0.000, +0.079) | 1.0000 | no |
| knn vs logreg | +0.000 (+0.000, +0.000) | 1.0000 | no |
| knn vs mlp | -0.026 (-0.079, +0.000) | 1.0000 | no |
| knn vs random_forest | +0.026 (+0.000, +0.079) | 1.0000 | no |
| logreg vs mlp | -0.026 (-0.079, +0.000) | 1.0000 | no |
| logreg vs random_forest | +0.026 (+0.000, +0.079) | 1.0000 | no |

## synthetic_hard
| A vs B | acc diff (95% CI) | p (Holm) | significant |
|---|---|---|---|
| knn vs random_forest | -0.192 (-0.228, -0.156) | 0.0000 | yes |
| logreg vs random_forest | -0.164 (-0.199, -0.129) | 0.0000 | yes |
| grad_boost vs knn | +0.140 (+0.099, +0.179) | 0.0000 | yes |
| grad_boost vs logreg | +0.112 (+0.079, +0.145) | 0.0000 | yes |
| mlp vs random_forest | -0.093 (-0.127, -0.059) | 0.0000 | yes |
| knn vs mlp | -0.099 (-0.139, -0.057) | 0.0000 | yes |
| grad_boost vs random_forest | -0.052 (-0.080, -0.024) | 0.0009 | yes |
| logreg vs mlp | -0.071 (-0.113, -0.029) | 0.0034 | yes |
| grad_boost vs mlp | +0.041 (+0.003, +0.079) | 0.0791 | no |
| knn vs logreg | -0.028 (-0.069, +0.016) | 0.2174 | no |

## wine
| A vs B | acc diff (95% CI) | p (Holm) | significant |
|---|---|---|---|
| knn vs logreg | -0.067 (-0.133, +0.000) | 1.0000 | no |
| knn vs mlp | -0.067 (-0.133, +0.000) | 1.0000 | no |
| knn vs random_forest | -0.067 (-0.133, +0.000) | 1.0000 | no |
| grad_boost vs knn | +0.044 (-0.022, +0.133) | 1.0000 | no |
| grad_boost vs logreg | -0.022 (-0.067, +0.000) | 1.0000 | no |
| grad_boost vs mlp | -0.022 (-0.067, +0.000) | 1.0000 | no |
| grad_boost vs random_forest | -0.022 (-0.067, +0.000) | 1.0000 | no |
| logreg vs mlp | +0.000 (+0.000, +0.000) | 1.0000 | no |
| logreg vs random_forest | +0.000 (+0.000, +0.000) | 1.0000 | no |
| mlp vs random_forest | +0.000 (+0.000, +0.000) | 1.0000 | no |
