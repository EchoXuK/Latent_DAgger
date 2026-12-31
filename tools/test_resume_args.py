"""Unit tests for pure-teacher and alternating-student --resume logic in train.py."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

TRAIN_PY = Path(__file__).resolve().parents[1] / "src" / "blinkmimic" / "train.py"


def _load_resume_helpers():
    source = TRAIN_PY.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(TRAIN_PY))
    wanted_funcs = {"merge_resume", "resolve_branch_a_reward_args"}
    wanted_assigns = {"BRANCH_A_REWARD_MAP"}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            nodes.append(node)
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names & wanted_assigns:
                nodes.append(node)
    mod = ast.Module(body=nodes, type_ignores=[])
    ns = {
        "os": os,
        "json": json,
        "math": math,
        "validate_route_b": lambda _args: None,
        "parser": argparse.ArgumentParser(prog="train.py"),
    }
    exec(compile(mod, str(TRAIN_PY), "exec"), ns)
    return ns["merge_resume"], ns["resolve_branch_a_reward_args"], ns["BRANCH_A_REWARD_MAP"], ns["parser"]


def _base_args(**overrides):
    data = dict(
        resume="logs/ckpt/last.pt",
        student_mode=None,
        predict_rel_root=None,
        cmd_dim=None,
        critic_prev_action=True,
        wm_joint_wrist_contact=False,
        branch_a_hold_scale=None,
        branch_a_nonboth_add=None,
        branch_a_pd_scale=None,
        branch_a_pd_u0=None,
        branch_a_pd_vel_scale=None,
        branch_a_pd_tail_cap=None,
        branch_a_pd_agg=None,
    )
    data.update(overrides)
    return SimpleNamespace(**data)


class ResumeArgsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        merge_resume, resolve_branch_a, branch_a_map, parser = _load_resume_helpers()
        cls.merge_resume = staticmethod(merge_resume)
        cls.resolve_branch_a = staticmethod(resolve_branch_a)
        cls.branch_a_map = branch_a_map
        cls.parser = parser

    def test_pure_teacher_resume_ignores_persisted_branch_a_and_defaults(self):
        prior = dict(
            student_mode="off",
            predict_rel_root=False,
            cmd_dim=7,
            branch_a_hold_scale=0.0,
            branch_a_nonboth_add=0.0,
            branch_a_pd_scale=0.0,
            branch_a_pd_u0=0.80,
            branch_a_pd_vel_scale=3.0,
            branch_a_pd_tail_cap=0.0,
            branch_a_pd_agg="lse",
            self_col_weight_h=2.0,
            self_col_weight_r=1.0,
            table_pen_weight=1.5,
        )
        args = _base_args(branch_a_hold_scale=0.0, branch_a_pd_u0=0.80)
        self.merge_resume(args, prior, explicit=frozenset())
        self.assertFalse(args.predict_rel_root)
        self.assertEqual(args.cmd_dim, 7)
        self.assertEqual(args.self_col_weight_h, 2.0)
        self.resolve_branch_a(
            args, self.parser, model_b_alternating=False, explicit=frozenset()
        )
        for key, _, default in self.branch_a_map:
            self.assertEqual(getattr(args, key), default)

    def test_pure_teacher_resume_rejects_explicit_branch_a(self):
        args = _base_args(branch_a_hold_scale=1.5)
        with self.assertRaises(SystemExit):
            self.resolve_branch_a(
                args, self.parser, model_b_alternating=False,
                explicit=frozenset({"branch_a_hold_scale"}),
            )

    def test_alternating_student_resume_without_flag_restores_branch_a(self):
        prior = dict(
            student_mode="alternating",
            wm_joint_wrist_contact=True,
            predict_rel_root=True,
            cmd_dim=10,
            branch_a_hold_scale=1.5,
            branch_a_nonboth_add=0.6,
            branch_a_pd_scale=1.0,
            branch_a_pd_u0=0.72,
            branch_a_pd_vel_scale=3.0,
            branch_a_pd_tail_cap=8.0,
            branch_a_pd_agg="lse",
        )
        args = _base_args()
        self.merge_resume(args, prior, explicit=frozenset())
        self.assertEqual(args.branch_a_hold_scale, 1.5)
        self.assertEqual(args.branch_a_nonboth_add, 0.6)
        self.assertEqual(args.branch_a_pd_u0, 0.72)
        self.assertEqual(args.branch_a_pd_tail_cap, 8.0)
        self.assertTrue(args.predict_rel_root)
        self.assertEqual(args.cmd_dim, 10)
        self.resolve_branch_a(
            args, self.parser, model_b_alternating=True,
            student_ck={"args": prior}, explicit=frozenset(),
        )
        self.assertEqual(args.branch_a_hold_scale, 1.5)
        self.assertEqual(args.branch_a_pd_u0, 0.72)


if __name__ == "__main__":
    unittest.main()
