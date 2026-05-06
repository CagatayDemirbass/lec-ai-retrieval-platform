from retrieval_platform.rerankers import build_reranker, prompt_template


def test_prompt_template_matches_nemotron_format() -> None:
    assert prompt_template("what is retrieval?", "a passage").startswith(
        "question:what is retrieval? \n \n passage:a passage"
    )


def test_build_reranker_routes_nemotron_without_loading_model(monkeypatch) -> None:
    class FakeNemotronReranker:
        def __init__(self, model_name: str = "nvidia/llama-nemotron-rerank-1b-v2") -> None:
            self.name = f"fake-nemotron:{model_name}"

    monkeypatch.setattr(
        "retrieval_platform.rerankers.NemotronReranker",
        FakeNemotronReranker,
    )

    assert build_reranker("nemotron").name == (
        "fake-nemotron:nvidia/llama-nemotron-rerank-1b-v2"
    )
    assert build_reranker("nvidia/llama-nemotron-rerank-1b-v2").name == (
        "fake-nemotron:nvidia/llama-nemotron-rerank-1b-v2"
    )
