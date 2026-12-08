"""두 파이썬 파일의 실행 코드가 같은지 본다(문서 문자열과 주석을 뺀 AST 비교). 문서만 고친 판이 코드를 건드리지 않았음을 보인다.

    python a2_code_same.py <파일 A> <파일 B>      # 같으면 종료 코드 0
    python a2_code_same.py --git <커밋> <경로>     # 그 커밋의 파일과 작업 트리의 파일

모듈·클래스·함수 본문의 첫 문장이 문자열 상수면(문서 문자열) 지운다. 주석은 AST에 없다. 그 밖의 문자열 상수(assert 메시지,
f-string)는 코드로 본다.
"""

import ast
import subprocess
import sys


def strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return tree


def dump(src):
    return ast.dump(strip_docstrings(ast.parse(src)), include_attributes=False)


def main():
    a = sys.argv[1:]
    if a and a[0] == "--git":
        rev, path = a[1], a[2]
        src_a = subprocess.run(["git", "show", f"{rev}:{path}"], check=True, capture_output=True).stdout.decode("utf-8")
        src_b = open(path, encoding="utf-8").read()
        names = (f"{rev}:{path}", path)
    else:
        src_a, src_b = (open(p, encoding="utf-8").read() for p in a[:2])
        names = tuple(a[:2])
    same = dump(src_a) == dump(src_b)
    print(f"{'same' if same else 'DIFFERENT'} code (docstrings ignored): {names[0]} vs {names[1]}")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
