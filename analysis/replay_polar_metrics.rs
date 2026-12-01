//! Run the Polar Stream Mini metric engine on ordered pilot ACC packets.
use std::io::{self, BufRead, Write};

use polar_h10_core::AccSample;
use polar_h10_metrics::{MetricEngine, MetricSelection, TimedAccBatch};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let packet_size: usize = args.next().ok_or("missing packet size")?.parse()?;
    let period_ns: u64 = args.next().ok_or("missing sample period")?.parse()?;
    let ids: Vec<_> = args.collect();
    if packet_size == 0 || period_ns == 0 || ids.is_empty() {
        return Err("expected a positive packet size and period, followed by metric IDs".into());
    }
    let mut engine =
        MetricEngine::with_selection(MetricSelection::from_ids(ids.iter().map(String::as_str)));
    let mut packet = Vec::with_capacity(packet_size);
    let mut output = io::BufWriter::new(io::stdout().lock());
    writeln!(output, "{}", ids.join(","))?;
    for (index, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        let axes = line
            .split(',')
            .map(str::parse::<i16>)
            .collect::<Result<Vec<_>, _>>()?;
        let &[x_mg, y_mg, z_mg] = axes.as_slice() else {
            return Err("expected three integer acceleration axes in mg".into());
        };
        packet.push(AccSample { x_mg, y_mg, z_mg });
        if packet.len() == packet_size {
            let metrics = engine.process_accelerometer_timed(
                &packet,
                TimedAccBatch {
                    // Recorded LSL timestamps overlap across packets. This regular sample
                    // clock is used only inside the filters. The join uses recorded endpoints.
                    newest_sensor_timestamp_ns: (index as u64 + 1) * period_ns,
                    sample_period_ns: period_ns,
                    clock_revision: 1,
                    clock_reset: false,
                    gap_before: false,
                },
            );
            for (column, id) in ids.iter().enumerate() {
                if column != 0 {
                    write!(output, ",")?;
                }
                if let Some(metric) = metrics.iter().find(|metric| metric.id == id) {
                    write!(output, "{}", metric.value)?;
                }
            }
            writeln!(output)?;
            packet.clear();
        }
    }
    if !packet.is_empty() {
        return Err("incomplete final ACC packet".into());
    }
    output.flush()?;
    Ok(())
}
