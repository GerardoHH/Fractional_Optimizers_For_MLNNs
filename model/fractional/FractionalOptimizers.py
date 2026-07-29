from model._compat import HAS_LEGACY_OPTIMIZER_API

if HAS_LEGACY_OPTIMIZER_API:
    ACTIVE_BACKEND = "tf210"
    from model.fractional._optimizers_tf210 import (
        FractionalSGD,
        FractionalAdam,
        FractionalRMSProp,
        AdaptiveFractionalSGD,
        create_fractional_optimizer,
    )
else:
    ACTIVE_BACKEND = "keras3"
    from model.fractional._optimizers_keras3 import (
        FractionalSGD,
        FractionalAdam,
        FractionalRMSProp,
        AdaptiveFractionalSGD,
        create_fractional_optimizer,
    )

FractionalRMSprop = FractionalRMSProp

__all__ = [
    "FractionalSGD",
    "FractionalAdam",
    "FractionalRMSProp",
    "FractionalRMSprop",
    "AdaptiveFractionalSGD",
    "create_fractional_optimizer",
    "ACTIVE_BACKEND",
]
