#%% Simulate various attacks
import netsquid as ns
import numpy as np
from netsquid.nodes import Node
from component import QuantumConnection, ClassicalConnection
from verifier import V0Protocol, V1Protocol, V2Protocol
from attacker import Alice_g


OUTCOME_NAMES = ('correct', 'wrong', 'loss', 'abort')


def _empty_outcome_counts():
    return {name: 0 for name in OUTCOME_NAMES}


def classify_commitment_result(v0_protocol, v1_protocol, v2_protocol):
    """Classify one attack round using the paper's four-outcome alphabet."""
    a = v0_protocol.get_answer()
    b = v1_protocol.get_answer()
    c = v2_protocol.get_answer()
    m = v0_protocol.get_result()
    commitments = (
        v0_protocol.get_commitment(),
        v1_protocol.get_commitment(),
        v2_protocol.get_commitment(),
    )

    if None in commitments:
        print('Abort: commitment missing')
        return 'abort'

    if commitments[0] != commitments[1] or commitments[0] != commitments[2]:
        print('Abort: commitment mismatch')
        return 'abort'

    if commitments[0] == 0:
        print('loss')
        return 'loss'

    print(a, b, c, m)

    if a is None or b is None or c is None or a == 'Loss' or b == 'Loss' or c == 'Loss':
        print('loss')
        return 'loss'

    if not (a == b == c) or m is None:
        print('Abort: inconsistent answers')
        return 'abort'

    if a == m:
        print('correct')
        return 'correct'

    print('Wrong')
    return 'wrong'


def check_commitment_result(v0_protocol, v1_protocol, v2_protocol):
    """Backward-compatible Boolean view of :func:`classify_commitment_result`."""
    return classify_commitment_result(v0_protocol, v1_protocol, v2_protocol) == 'correct'


#%%
def random_guess(round, distance, x, y, z, measurement_error=0, loss_rate=0.2,
                 spam=False, return_outcomes=False):
    fibre_distance = np.arange(1, distance)
    p_err = []
    time = []
    outcome_rates = {name: [] for name in OUTCOME_NAMES}
    for d in fibre_distance:
        correct_counter = 0
        outcome_counts = _empty_outcome_counts()
        for i in range(round):
            ns.sim_reset()
            # Init three nodes
            node_v0 = Node('v0', port_names = ['quantum', 'v0p'])
            node_v1 = Node('v1', port_names=['v1p'])
            node_v2 = Node('v2', port_names=['v2p'])
            # Init attackers
            node_Alice = Node('A', port_names=['Alice_q', 'Alice_c0', 'Alice_c1', 'Alice_c2'])
            # Classical channel with delay = distance/3e5, connection between V0 and A
            c_connection1 = ClassicalConnection(length=d, name='p0v1', direction='Bi')
            node_v0.ports['v0p'].connect(c_connection1.ports['A'])
            node_Alice.ports['Alice_c0'].connect(c_connection1.ports['B'])
            # Classical connection between P and V1
            c_connection2 = ClassicalConnection(length=d, name='v1p', direction='Bi')
            node_v1.ports['v1p'].connect(c_connection2.ports['A'])
            node_Alice.ports['Alice_c1'].connect(c_connection2.ports['B'])
            # Classical connection between P and V2
            c_connection3 = ClassicalConnection(length=d, name='v2p', direction='Bi')
            node_v2.ports['v2p'].connect(c_connection3.ports['A'])
            node_Alice.ports['Alice_c2'].connect(c_connection3.ports['B'])
            # Quantum connection between V0 and P, with delay = d/2e5, and attenuation
            q_connection = QuantumConnection(name="Channel_A2B", length=d, direction='A2B',  p_loss_length=loss_rate)
            node_v0.ports['quantum'].connect(q_connection.ports['A'])
            node_Alice.ports['Alice_q'].connect(q_connection.ports['B'])

            v0_protocol = V0Protocol(node=node_v0, x=x, y=y, z=z, len=d, p=measurement_error, spam=spam)
            Alice_protocol = Alice_g(node=node_Alice, len=d)
            v1_protocol = V1Protocol(node=node_v1, y=y, len=d)
            v2_protocol = V2Protocol(node=node_v2, z=z, len=d)
            # Start protocol
            Alice_protocol.start()
            v0_protocol.start()
            v1_protocol.start()
            v2_protocol.start()
            
            stats = ns.sim_run()
            outcome = classify_commitment_result(v0_protocol, v1_protocol, v2_protocol)
            outcome_counts[outcome] += 1
            if outcome == 'correct':
                correct_counter = correct_counter + 1
            # Reset the timer
            ns.sim_reset()

        time.append(v0_protocol.get_elapsed_time())
        p_err.append((round-correct_counter)/round)
        for name in OUTCOME_NAMES:
            outcome_rates[name].append(outcome_counts[name] / round)
    if return_outcomes:
        return {
            'distance_km': fibre_distance,
            'error_rate': np.asarray(p_err),
            'elapsed_time_ns': np.asarray(time),
            'outcome_rates': {
                name: np.asarray(values)
                for name, values in outcome_rates.items()
            },
        }
    return p_err, fibre_distance, time
#%%
def random_guess_photon_loss(round, eta, x, y, z, measurement_error=0,
                             spam=False, return_outcomes=False):
    d = 10
    p_err = []
    outcome_rates = {name: [] for name in OUTCOME_NAMES}
    for e in eta:
        correct_counter = 0
        outcome_counts = _empty_outcome_counts()
        for i in range(round):
            ns.sim_reset()
            # Init three nodes
            node_v0 = Node('v0', port_names = ['quantum', 'v0p'])
            node_v1 = Node('v1', port_names=['v1p'])
            node_v2 = Node('v2', port_names=['v2p'])
            # Init attackers
            node_Alice = Node('A', port_names=['Alice_q', 'Alice_c0', 'Alice_c1', 'Alice_c2'])
            # Classical channel with delay = distance/3e5, connection between V0 and A
            c_connection1 = ClassicalConnection(length=d, name='p0v1', direction='Bi')
            node_v0.ports['v0p'].connect(c_connection1.ports['A'])
            node_Alice.ports['Alice_c0'].connect(c_connection1.ports['B'])
            # Classical connection between P and V1
            c_connection2 = ClassicalConnection(length=d, name='v1p', direction='Bi')
            node_v1.ports['v1p'].connect(c_connection2.ports['A'])
            node_Alice.ports['Alice_c1'].connect(c_connection2.ports['B'])
            # Classical connection between P and V2
            c_connection3 = ClassicalConnection(length=d, name='v2p', direction='Bi')
            node_v2.ports['v2p'].connect(c_connection3.ports['A'])
            node_Alice.ports['Alice_c2'].connect(c_connection3.ports['B'])
            # Quantum connection between V0 and P, with delay = d/2e5, and attenuation
            q_connection = QuantumConnection(name="Channel_A2B", length=d, direction='A2B',  p_loss_length=e/2)
            node_v0.ports['quantum'].connect(q_connection.ports['A'])
            node_Alice.ports['Alice_q'].connect(q_connection.ports['B'])

            v0_protocol = V0Protocol(node=node_v0, x=x, y=y, z=z, len=d, p=measurement_error, spam=spam)
            Alice_protocol = Alice_g(node=node_Alice, len=d)
            v1_protocol = V1Protocol(node=node_v1, y=y, len=d)
            v2_protocol = V2Protocol(node=node_v2, z=z, len=d)
            # Start protocol
            Alice_protocol.start()
            v0_protocol.start()
            v1_protocol.start()
            v2_protocol.start()
            
            stats = ns.sim_run()
            outcome = classify_commitment_result(v0_protocol, v1_protocol, v2_protocol)
            outcome_counts[outcome] += 1
            if outcome == 'correct':
                correct_counter = correct_counter + 1
            # Reset the timer
            ns.sim_reset()
        p_err.append((round-correct_counter)/round)
        for name in OUTCOME_NAMES:
            outcome_rates[name].append(outcome_counts[name] / round)
    if return_outcomes:
        return {
            'eta_input': np.asarray(eta),
            'error_rate': np.asarray(p_err),
            'outcome_rates': {
                name: np.asarray(values)
                for name, values in outcome_rates.items()
            },
        }
    return p_err
