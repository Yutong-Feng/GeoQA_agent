"""Assembles the platform page from the template, the framework figure, the catalog results, the real-answer review and the translations.

Run experiments/eval/run_old.py first: it writes data/old_eval.json, the review of the old question bank's real answers.
"""
import json
t = open("template.html", encoding="utf-8").read()
fig = open("../figure/validation_graph_framework.svg", encoding="utf-8").read()
data = open("../cases/catalog_results.json", encoding="utf-8").read()
real = json.dumps(json.load(open("../../data/old_eval.json", encoding="utf-8")), ensure_ascii=False).replace("</", "<\\/")  # answer text must not close the script
kleene = open("kleene.js", encoding="utf-8").read()
zh = open("zh.json", encoding="utf-8").read()
open("validation_platform.html", "w", encoding="utf-8").write(
    t.replace("__FIGURE__", fig).replace("__DATA__", data).replace("__REAL__", real).replace("__KLEENE__", kleene).replace("__ZH__", zh))
