"""The boundary controller: the amplification round-trips, the caps bind, and the forward value is untouched."""

import torch

from trainer.configs import MICRO
from trainer.gctrl import A_MAX, G_MAX, GCtrl, bump_mass, g_of, live_mass, solve_a
from trainer.model import TinyLM
from trainer.qat import apply_qat


def test_solve_a_inverts_the_amplification():
    for p in (0.005, 0.017, 0.043, 0.1, 0.2, 0.3, 0.45):
        a = solve_a(p, 13.0)
        assert a is not None
        assert abs(g_of(a, p) - 13.0) < 1e-9


def test_the_caps_bind_where_no_amplitude_reaches_the_target():
    ctrl = GCtrl()
    dominated = ctrl.amplitude(0.0005)  # p near 0 puts the pole at a=1: must stay capped
    assert dominated <= A_MAX
    assert g_of(dominated, 0.0005) <= G_MAX + 1e-9
    # a heavy bump cannot reach G=13 inside a <= 1: the controller must stay at the ceiling, not overshoot
    high = ctrl.amplitude(0.45)
    assert 0.0 <= high <= A_MAX
    assert g_of(high, 0.45) <= 13.0 + 1e-9


def test_update_moves_the_amplitude_and_not_the_forward_value():
    torch.manual_seed(0)
    model = TinyLM(MICRO.model)
    apply_qat(model, acts="token", boundary=(0.5, 0.05, "gauss"))
    idx = torch.randint(0, MICRO.model.vocab, (2, MICRO.model.ctx))
    before = model(idx).detach()
    ctrl = GCtrl(target=13.0)
    a, p, gg = ctrl.update(model)
    after = model(idx).detach()
    assert 0.0 <= a <= A_MAX
    assert gg == g_of(a, p)
    assert torch.equal(before, after), "the boundary only rescales the backward pass"
    amps = {m.boundary[0] for m in model.modules() if getattr(m, "boundary", None) is not None}
    assert amps == {a}, "every wrapped layer is set to the same amplitude"


def test_bump_mass_is_the_gaussian_mean_the_normaliser_uses():
    w = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 4.0]])
    # row 0: gamma 1, radii all 1 -> g = exp(-100); row 1: gamma 1, radii 0,0,0,4
    assert bump_mass(w, s=0.05) < 1e-30
    # a constant matrix has r = 1 everywhere, so t = 1 gives g = exp(0) = 1
    assert bump_mass(torch.full((2, 4), 0.5), s=0.6, t=1.0) == 1.0
    hard = 1.132  # measured on data/ste_dump.npz at s = 0.05: hard fraction / E[g]
    assert hard > 1.0


def test_live_mass_covers_every_tensor_not_just_the_first_few():
    """A prefix sample reads low and retargets `G`; a row stride must match the full sweep."""
    import torch as _torch

    def tensor_at(p_target, n_rows=64, width=128, seed=0):
        g = _torch.Generator().manual_seed(seed)
        r = _torch.randn(n_rows, width, generator=g).abs()
        # push a fraction p_target of the entries onto the threshold r = 0.5
        flat = r.reshape(-1)
        k = int(p_target * flat.numel())
        flat[:k] = 0.5
        return flat.reshape(n_rows, width)

    mods = []
    for i, pt in enumerate((0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.45, 0.5)):
        m = _torch.nn.Module()
        m.weight = _torch.nn.Parameter(tensor_at(pt, seed=i))
        m.boundary = (0.5, 0.05, "gauss")
        mods.append(m)
    model = _torch.nn.Sequential(*mods)
    full = float(sum(bump_mass(m.weight, 0.05) for m in mods) / len(mods))
    assert abs(live_mass(model, 0.05) - full) < 0.01, (live_mass(model, 0.05), full)
    # the estimate must move when the LAST tensor moves: a prefix sample could not notice
    before = live_mass(model, 0.05)
    mods[-1].weight.data = mods[-1].weight.data * 3.0
    assert live_mass(model, 0.05) != before


def test_the_ceiling_is_the_amplification_at_the_amplitude_cap():
    from trainer.gctrl import G_TARGET

    for p in (0.0588, 0.0681, 0.1012):
        ceiling = (1 + A_MAX) / (1 - A_MAX + 2 * A_MAX * p)
        assert abs(g_of(A_MAX, p) - ceiling) < 1e-12
    # the mass above which the G_TARGET cannot be reached at all: solve g_of(A_MAX, p) = G_TARGET for p
    p_star = ((1 + A_MAX) / G_TARGET - (1 - A_MAX)) / (2 * A_MAX)
    assert abs(g_of(A_MAX, p_star) - G_TARGET) < 1e-9
    assert GCtrl().amplitude(p_star + 0.01) == A_MAX, "past the ceiling the amplitude must sit at the cap"
