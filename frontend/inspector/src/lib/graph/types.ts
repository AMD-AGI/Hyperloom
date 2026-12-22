// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import type { Edge, Node } from "@xyflow/svelte";
import type { PairEdge } from "./edges";
import type { LabelSpot } from "./layout";
import type { RunNode } from "./nodes";

export type GraphNodeType = Node<{ node: RunNode; selected: boolean; faded: boolean }, "run">;
export type GraphEdgeType = Edge<{ pair: PairEdge; faded: boolean; path: string; label: LabelSpot | null }, "run">;
