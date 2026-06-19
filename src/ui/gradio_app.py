"""Minimal Gradio UI for the refactored service layer."""

from __future__ import annotations

import argparse
import json

import gradio as gr

from src.service.app_service import AppService


def build_app(config_path: str):
    service = AppService(config_path)

    def run(user_input: str):
        result = service.run(user_input)
        return (
            result.final_answer,
            result.generated_code or "",
            json.dumps(result.evidence_pack, ensure_ascii=False, indent=2),
            json.dumps(result.verifier_report, ensure_ascii=False, indent=2),
            json.dumps(result.metrics, ensure_ascii=False, indent=2),
        )

    with gr.Blocks(title="ROCm-FPGA Research Engine") as demo:
        gr.Markdown("# ROCm-FPGA Research Engine")
        inp = gr.Textbox(label="FPGA/HLS 任务", lines=5)
        btn = gr.Button("Run")
        out_answer = gr.Markdown(label="最终回答")
        out_code = gr.Code(label="生成代码", language="cpp")
        out_evidence = gr.Code(label="Evidence Pack", language="json")
        out_verifier = gr.Code(label="Verifier Report", language="json")
        out_metrics = gr.Code(label="Metrics", language="json")
        btn.click(run, inputs=[inp], outputs=[out_answer, out_code, out_evidence, out_verifier, out_metrics])
    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    args = parser.parse_args()
    build_app(args.config).launch(server_name=args.server_name, server_port=args.server_port)


if __name__ == "__main__":
    main()
