package edu.g064.sim;

import org.cloudsimplus.brokers.DatacenterBrokerSimple;
import org.cloudsimplus.builders.tables.CloudletsTableBuilder;
import org.cloudsimplus.cloudlets.Cloudlet;
import org.cloudsimplus.cloudlets.CloudletSimple;
import org.cloudsimplus.core.CloudSimPlus;
import org.cloudsimplus.datacenters.DatacenterSimple;
import org.cloudsimplus.hosts.Host;
import org.cloudsimplus.hosts.HostSimple;
import org.cloudsimplus.resources.Pe;
import org.cloudsimplus.resources.PeSimple;
import org.cloudsimplus.utilizationmodels.UtilizationModelDynamic;
import org.cloudsimplus.vms.Vm;
import org.cloudsimplus.vms.VmSimple;

import java.util.ArrayList;
import java.util.List;

/**
 * Phase-0 smoke test: 2 heterogeneous hosts, 2 VMs, 4 cloudlets.
 * Proves CloudSim Plus is on the classpath and the simulation engine runs.
 */
public final class SmokeTest {
    public static void main(String[] args) {
        CloudSimPlus sim = new CloudSimPlus();

        List<Host> hosts = new ArrayList<>();
        hosts.add(host(4, 1000));   // slow host: 4 cores @ 1000 MIPS
        hosts.add(host(8, 2500));   // fast host: 8 cores @ 2500 MIPS
        new DatacenterSimple(sim, hosts);

        DatacenterBrokerSimple broker = new DatacenterBrokerSimple(sim);
        List<Vm> vms = List.of(
                new VmSimple(1000, 2).setRam(2048).setBw(1000).setSize(10_000),
                new VmSimple(2500, 4).setRam(4096).setBw(1000).setSize(10_000));
        broker.submitVmList(vms);

        List<Cloudlet> cloudlets = new ArrayList<>();
        for (int i = 0; i < 4; i++) {
            Cloudlet c = new CloudletSimple(20_000L * (i + 1), 1)
                    .setUtilizationModelCpu(new UtilizationModelDynamic(1.0))
                    .setUtilizationModelRam(new UtilizationModelDynamic(0.1))
                    .setUtilizationModelBw(new UtilizationModelDynamic(0.1));
            cloudlets.add(c);
        }
        broker.submitCloudletList(cloudlets);

        sim.start();
        new CloudletsTableBuilder(broker.getCloudletFinishedList()).build();
        System.out.println("SMOKE_OK finished=" + broker.getCloudletFinishedList().size());
    }

    private static Host host(int cores, double mips) {
        List<Pe> pes = new ArrayList<>();
        for (int i = 0; i < cores; i++) pes.add(new PeSimple(mips));
        return new HostSimple(16_384, 10_000, 1_000_000, pes);
    }
}
