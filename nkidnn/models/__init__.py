"""모델 구현. 커널이 바꿔 끼울 단위(블록의 반쪽)를 모듈 경계로 둔다.

아래 이름은 처음 쓸 때 cosmos_predict2에서 불러온다(지연 import). 패키지를 import하는 것만으로 torch를 불러오지
않게 해서, torch가 없는 환경(WSL 시뮬레이터)에서도 `nkidnn.models.specs`를 import할 수 있다.
`from nkidnn.models import cosmos_predict2` 같은 하위 모듈 import와 `from nkidnn.models import build_model` 같은
이름 import는 전과 같이 된다.
"""

__all__ = [
    "CosmosPredict2Config",
    "CosmosPredict2DiT",
    "LLMAdapterConfig",
    "build_model",
    "config_from_state_dict",
    "strip_state_dict_prefix",
]


def __getattr__(name):
    # 예전에는 패키지 import가 cosmos_predict2를 불러와 `nkidnn.models.cosmos_predict2`도 import 없이 보였다
    if name in __all__ or name == "cosmos_predict2":
        import importlib
        # `from . import ...`는 이 __getattr__를 다시 불러 무한 재귀가 된다. 하위 모듈을 직접 import한다
        cp2 = importlib.import_module(".cosmos_predict2", __name__)
        return cp2 if name == "cosmos_predict2" else getattr(cp2, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
