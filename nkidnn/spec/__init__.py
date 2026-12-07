"""블록 명세와 블록 계획: 융합 블록 커널에 정적 인자로 넘기는 값.

커널 층(생성기)은 이것만 보고 모델은 모른다. 모델별 배선은 `nkidnn/models/specs/`에 있다.
이 패키지는 nki·torch 없이 import된다.
"""

from nkidnn.spec.blockspec import (
    AttnHalf,
    BlockPlan,
    BlockSpec,
    FfnHalf,
    StagePlan,
    from_tuple,
    spec_classes,
)

__all__ = ["AttnHalf", "BlockPlan", "BlockSpec", "FfnHalf", "StagePlan", "from_tuple", "spec_classes"]
