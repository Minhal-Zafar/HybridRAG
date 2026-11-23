import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hybridrag.prepare import clean_k8s, clean_langchain


def test_python_imports_in_code_survive():
    body = "import Foo from '/snippets/x.mdx';\n```python\nimport os\nfrom a import b\n```\n"
    out = clean_langchain(body)
    assert "import os" in out and "from a import b" in out and "/snippets/" not in out


def test_glossary_tooltip_without_text_keeps_term():
    out = clean_k8s('A {{< glossary_tooltip term_id="init-container" >}} and {{< glossary_tooltip text="Pods" term_id="pod" >}}.')
    assert out == "A init container and Pods."


def test_code_sample_inlined_in_both_attribute_orders():
    a = clean_k8s('{{% code_sample file="policy/zookeeper-pod-disruption-budget-minavailable.yaml" %}}')
    b = clean_k8s('{{< code_sample language="yaml" file="/policy/zookeeper-pod-disruption-budget-minavailable.yaml" >}}')
    assert a == b and "```yaml" in a and "minAvailable" in a
