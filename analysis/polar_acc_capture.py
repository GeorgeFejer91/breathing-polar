"""Publish the original Polar acceleration datagrams for the session recorder."""

import base64
from itertools import count

from polar_packet_readout import decode_packet, osc_address_field

RAW_ACC_NAME = "respyra_polar_raw_acc"
RAW_ACC_TYPE = "PolarRawAcc"
RAW_ACC_LABELS = ("receive_sequence", "osc_datagram_base64")


def start_capture(source_id):
    import pylsl

    info = pylsl.StreamInfo(
        RAW_ACC_NAME, RAW_ACC_TYPE, len(RAW_ACC_LABELS), 0, pylsl.cf_string, source_id
    )
    channels = info.desc().append_child("channels")
    for label in RAW_ACC_LABELS:
        channels.append_child("channel").append_child_value("label", label)
    outlet = pylsl.StreamOutlet(info)
    sequence = count(1)

    def publish(packet, datagram):
        payload = base64.b64encode(datagram).decode("ascii")
        outlet.push_sample([str(next(sequence)), payload], timestamp=packet.received_s)

    return publish


def decode_capture(native_receipts, rows, address):
    """Recover complete packets and reject recorder gaps after capture begins."""
    address_field = osc_address_field(address)
    previous = None
    decoded = []
    for receipt, (ordinal, payload) in zip(native_receipts, rows, strict=True):
        try:
            sequence = int(ordinal)
        except ValueError as error:
            raise ValueError("Invalid raw OSC receive sequence") from error
        if sequence < 1 or (previous is not None and sequence != previous + 1):
            raise ValueError("The XDF raw OSC receive sequence has a gap or duplicate")
        try:
            datagram = base64.b64decode(payload, validate=True)
        except ValueError as error:
            raise ValueError("Invalid archived OSC datagram encoding") from error
        packet = decode_packet(datagram, address_field, float(receipt))
        if packet is None:
            raise ValueError(
                "An archived OSC datagram disagrees with the Polar setup address or framing"
            )
        decoded.append((sequence, packet))
        previous = sequence
    return decoded
