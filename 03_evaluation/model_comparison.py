# =============================================================================
# 파일 위치: 03_evaluation/model_comparison.py
# 역할: 생성 모델만 바꿔서 같은 judge 지표로 비교하는 스크립트
#
# 사용법:
#   cd 프로젝트_루트/
#   python 03_evaluation/model_comparison.py
# =============================================================================

COMPARE_VERSION = "model_comparison_1"
GEN_MODELS = ["gpt-4o-mini", "gpt-5-nano"]
JUDGE_MODEL = "gpt-4o-mini"
GEN_TEMPERATURE = 0.72  # 기존 backend_core.py 기본값
FORCE_REBUILD_VECTORSTORE = False

import os
import sys
import time
import json
import datetime
from pathlib import Path

_EVAL_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _EVAL_DIR.parent
_MODELS_DIR = _PROJECT_DIR / "02_model_logic"
_DATA_PREP = _PROJECT_DIR / "01_data_prep"

for _p in [str(_MODELS_DIR), str(_DATA_PREP), str(_EVAL_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dotenv import load_dotenv

load_dotenv(_PROJECT_DIR / ".env")

import evaluate_cli as judge_cli
from data_loader import load_places, load_dev
from backend_core import (
    load_or_create_vectorstore,
    rag_retrieve,
    build_context,
    gen_answer,
)
from prompt_templates import SYSTEM_PROMPT
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


TOP_K = judge_cli.TOP_K
TEST_QUERY = judge_cli.TEST_QUERY
BATCH_QUERIES = list(judge_cli.BATCH_QUERIES)


def get_generation_chain(model_name: str):
    api_key = os.environ.get("OPENAI_API_KEY", "")
    llm = ChatOpenAI(
        model=model_name,
        temperature=GEN_TEMPERATURE,
        api_key=api_key or None,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{user_message}"),
    ])
    return prompt | llm | StrOutputParser()


def run_single_for_model(
    df,
    dev_df,
    vectorstore,
    chain,
    model_name: str,
    query: str,
    verbose: bool = True,
) -> dict:
    t0 = time.perf_counter()

    pids = rag_retrieve(vectorstore, query, df=df, n=TOP_K)
    if not pids:
        print(f"⚠️  [{model_name}] 검색 결과 없음")
        return {}

    ctx = build_context(df, dev_df, pids, query=query)
    answer = gen_answer(chain, query, ctx)
    elapsed = round(time.perf_counter() - t0, 2)

    print("   🔍 GPT judge 평가 중...", end="", flush=True)
    try:
        eval_result = judge_cli._call_judge(query, ctx, answer)
    except Exception as e:
        eval_result = {"error": str(e)}
    print(" 완료")

    result = {
        "gen_model": model_name,
        "judge_model": JUDGE_MODEL,
        "query": query,
        "retrieved": pids,
        "context": ctx,
        "answer": answer,
        "elapsed_sec": elapsed,
        "eval": eval_result,
    }

    if verbose:
        _print_result_with_model(result)

    return result


def _print_result_with_model(result: dict) -> None:
    print(f"  🤖 생성 모델 : {result['gen_model']}")
    print(f"  ⚖️ Judge 모델 : {result['judge_model']}")
    judge_cli._print_result(result)


def compute_average_scores(results: list[dict]) -> dict:
    avg_scores = {}
    valid_results = [r for r in results if "error" not in r.get("eval", {})]

    answerable_res = [
        r for r in valid_results if r.get("eval", {}).get("answerable", True)
    ]
    for metric in [
        "faithfulness",
        "context_recall",
        "context_precision",
        "answer_relevance",
        "tone_friendliness",
    ]:
        vals = [
            r.get("eval", {}).get("scores", {}).get(metric, {}).get("score")
            for r in answerable_res
        ]
        vals = [float(v) for v in vals if v is not None]
        if vals:
            avg_scores[metric] = round(sum(vals) / len(vals), 3)

    unanswerable_res = [
        r for r in valid_results if not r.get("eval", {}).get("answerable", True)
    ]
    for source_metric, target_key in [
        ("unanswerable_response", "unanswerable_response"),
        ("tone_friendliness", "unanswerable_tone_friendliness"),
    ]:
        vals = [
            r.get("eval", {}).get("scores", {}).get(source_metric, {}).get("score")
            for r in unanswerable_res
        ]
        vals = [float(v) for v in vals if v is not None]
        if vals:
            avg_scores[target_key] = round(sum(vals) / len(vals), 3)

    return avg_scores


def build_model_summary(model_name: str, results: list[dict]) -> dict:
    valid_results = [r for r in results if "error" not in r.get("eval", {})]
    answerable_count = sum(
        1 for r in valid_results if r.get("eval", {}).get("answerable", True)
    )
    unanswerable_count = sum(
        1 for r in valid_results if not r.get("eval", {}).get("answerable", True)
    )
    elapsed_vals = [r.get("elapsed_sec", 0) for r in results]

    return {
        "gen_model": model_name,
        "judge_model": JUDGE_MODEL,
        "queries_count": len(results),
        "valid_eval_count": len(valid_results),
        "eval_error_count": len(results) - len(valid_results),
        "answerable_count": answerable_count,
        "unanswerable_count": unanswerable_count,
        "avg_elapsed_sec": round(sum(elapsed_vals) / len(elapsed_vals), 2)
        if elapsed_vals else 0.0,
        "average_scores": compute_average_scores(results),
    }


def print_model_overview(model_summaries: list[dict]) -> None:
    sep = judge_cli._separator("=")
    thin = judge_cli._separator("─")

    print(f"\n{sep}")
    print("  🤖 생성 모델 비교 요약")
    print(thin)

    for summary in model_summaries:
        print(f"  [{summary['gen_model']}]")
        print(
            f"    queries={summary['queries_count']} | "
            f"valid_eval={summary['valid_eval_count']} | "
            f"errors={summary['eval_error_count']} | "
            f"answerable={summary['answerable_count']} | "
            f"unanswerable={summary['unanswerable_count']} | "
            f"avg_time={summary['avg_elapsed_sec']}초"
        )
        for metric, score in summary["average_scores"].items():
            print(f"    - {metric}: {score:.3f}")
        print()

    print(sep)


def save_model_comparison(
    model_results: dict[str, list[dict]],
    model_summaries: list[dict],
) -> None:
    safe_version = COMPARE_VERSION.replace("/", "-").replace("\\", "-").replace(":", "-")
    history_file = _EVAL_DIR / f"{safe_version}.json"

    if history_file.exists():
        print(f"  ⚠️  '{history_file.name}' 파일이 이미 존재합니다. 덮어씁니다.")

    payload = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "comparison_version": COMPARE_VERSION,
        "judge_model": JUDGE_MODEL,
        "generation_models": GEN_MODELS,
        "generation_temperature": GEN_TEMPERATURE,
        "top_k": TOP_K,
        "test_query": TEST_QUERY,
        "batch_queries": BATCH_QUERIES,
        "model_summaries": model_summaries,
        "results_by_model": model_results,
    }

    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=4)

    print(f"\n  💾 [Comparison {COMPARE_VERSION}] '{history_file.name}' 저장 완료!")


def main():
    judge_cli.JUDGE_MODEL = JUDGE_MODEL

    print(judge_cli._separator("="))
    print("  베베노리 생성 모델 비교 CLI")
    print(judge_cli._separator("="))
    print(f"\n▶ 생성 모델: {', '.join(GEN_MODELS)}")
    print(f"▶ Judge 모델: {JUDGE_MODEL}")

    print("\n▶ 데이터 로드 중...")
    df = load_places()
    dev_df = load_dev()
    print(f"   장소: {len(df)}개  발달: {len(dev_df)}행")

    print("▶ 벡터 스토어 준비 중...")
    vectorstore = load_or_create_vectorstore(
        df,
        force_rebuild=FORCE_REBUILD_VECTORSTORE,
    )

    model_results: dict[str, list[dict]] = {}
    model_summaries: list[dict] = []
    queries = [TEST_QUERY, *BATCH_QUERIES]

    for model_name in GEN_MODELS:
        print(f"\n{judge_cli._separator()}")
        print(f"  [생성 모델] {model_name}")
        print("▶ LLM 체인 초기화 중...")
        chain = get_generation_chain(model_name)

        current_results = []
        for idx, query in enumerate(queries, start=1):
            mode_label = "단일 테스트" if idx == 1 else "배치 테스트"
            print(f"\n  ▷ ({mode_label}) [{model_name}] {query}")
            result = run_single_for_model(
                df=df,
                dev_df=dev_df,
                vectorstore=vectorstore,
                chain=chain,
                model_name=model_name,
                query=query,
            )
            if result:
                current_results.append(result)

        model_results[model_name] = current_results
        model_summaries.append(build_model_summary(model_name, current_results))

        if current_results:
            print(f"\n  📊 [{model_name}] 요약")
            judge_cli._print_batch_summary(current_results)

    print_model_overview(model_summaries)
    save_model_comparison(model_results, model_summaries)


if __name__ == "__main__":
    main()
