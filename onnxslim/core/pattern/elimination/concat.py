from onnxslim.core.pattern import Pattern, PatternMatcher
from onnxslim.core.pattern.registry import register_fusion_pattern
from onnxslim.utils import normalize_axis


@register_fusion_pattern(priority=1)
class ConcatPatternMatcher(PatternMatcher):
    def __init__(self, priority):
        """Initializes the ConcatPatternMatcher with a specified priority using a predefined graph pattern."""
        pattern = Pattern(
            """
            input      input       0  1 concat_0
            Concat     concat_0    1+ 1 input concat_1
            Concat     concat_1    1* 1 concat_0 output
            output     output      1  0 concat_1
            """
        )
        super().__init__(pattern, priority)

    @property
    def name(self):
        """Returns the name of the elimination pattern, 'EliminationConcat'."""
        return "EliminationConcat"

    def rewrite(self, opset=11):
        """Rewrites an elimination pattern for concat nodes by optimizing nested slice operations."""
        match_case = {}

        node_concat_0 = self.concat_0
        users_node_concat_0 = node_concat_0.users
        node_concat_1 = self.concat_1
        node_concat_0_axis = node_concat_0.attrs.get("axis", 0)
        node_concat_1.attrs.get("axis", 0)

        if all(user.op == "Concat" and user.attrs.get("axis", 0) == node_concat_0_axis for user in users_node_concat_0):
            index = node_concat_1.inputs.index(node_concat_0.outputs[0])
            node_concat_1.inputs.pop(index)
            for i, item in enumerate(node_concat_0.inputs):
                node_concat_1.inputs.insert(index + i, item)
            inputs = list(node_concat_1.inputs)
            outputs = list(node_concat_1.outputs)
            concat_name = node_concat_1.outputs[0].name
            node_concat_1.inputs.clear()
            node_concat_1.outputs.clear()

            # Let graph cleanup detach the inner Concat when it is genuinely
            # unused. This keeps output-sensitive removal in one place and
            # avoids prematurely orphaning externally observable tensors.

            attrs = {"axis": node_concat_0_axis}

            match_case[concat_name] = {
                "op": "Concat",
                "inputs": inputs,
                "outputs": outputs,
                "name": concat_name,
                "attrs": attrs,
                "domain": None,
            }

        return match_case


@register_fusion_pattern(priority=1)
class SplitConcatPatternMatcher(PatternMatcher):
    """Removes Split -> Concat round trips.

    Every complete, in-order run of one Split's outputs inside a Concat (along the Split axis) is replaced by the
    Split input: ``Concat(Split(x))`` becomes ``Identity(x)`` and ``Concat(y, *Split(x), z)`` becomes
    ``Concat(y, x, z)``.
    """

    def __init__(self, priority):
        """Initializes the matcher anchored on a Concat; the Split producers are verified in parameter_check."""
        pattern = Pattern(
            """
            Concat  concat  1+ 1 ? output
            output  output  1  0 concat
            """
        )
        super().__init__(pattern, priority)

    @property
    def name(self):
        return "EliminationSplitConcat"

    @staticmethod
    def _split_axis_matches(split, concat_axis):
        if len(split.outputs) == 1:
            # The sole Split output already equals the original input.
            return True
        if concat_axis is None:
            return False
        shape = split.inputs[0].shape
        rank = len(shape) if shape is not None else None
        split_axis = normalize_axis(split.attrs.get("axis", 0), rank)
        concat_axis = normalize_axis(concat_axis, rank)
        # Without a known rank, -1 and 3 cannot be proven equal; stay conservative.
        return split_axis is not None and split_axis == concat_axis

    def parameter_check(self):
        """Checks that the Concat contains at least one collapsible run of Split outputs."""
        concat = self.concat
        if concat.domain not in (None, "") or len(concat.outputs) != 1:
            return False

        # The pattern anchors on Concat because PatternMatcher exposes Split feeds
        # as output tensors; Split producers are inspected here instead.
        inputs = concat.inputs
        axis = concat.attrs.get("axis")
        new_inputs = []
        changed = False
        i = 0
        while i < len(inputs):
            tensor = inputs[i]
            if len(tensor.inputs) == 1:
                split = tensor.inputs[0]
                end = i + len(split.outputs)
                if (
                    split.op == "Split"
                    and split.domain in (None, "")
                    and split.inputs
                    and end <= len(inputs)
                    and all(actual is expected for actual, expected in zip(inputs[i:end], split.outputs))
                    and self._split_axis_matches(split, axis)
                ):
                    new_inputs.append(split.inputs[0])
                    i = end
                    changed = True
                    continue
            new_inputs.append(tensor)
            i += 1
        self.new_inputs = new_inputs
        return changed

    def rewrite(self, opset=11):
        """Rewrites the Concat with collapsed inputs, or into an Identity when a single input remains."""
        concat = self.concat
        outputs = list(concat.outputs)
        concat.inputs.clear()
        concat.outputs.clear()

        # Cleanup removes a Split only if its outputs are no longer used.
        single_input = len(self.new_inputs) == 1
        return {
            outputs[0].name: {
                "op": "Identity" if single_input else "Concat",
                "inputs": self.new_inputs,
                "outputs": outputs,
                "name": concat.name,
                "attrs": {} if single_input else dict(concat.attrs),
                "domain": None,
            }
        }
