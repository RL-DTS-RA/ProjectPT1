package edu.g064.sim;

import py4j.GatewayServer;

/**
 * Py4J entry point. Python starts this jar, then calls methods on the entry point.
 * Phase 0 only exposes ping(); later phases expose the simulation environment.
 * Usage: java -cp cloudsim-sim.jar edu.g064.sim.Gateway [port]
 */
public final class Gateway {
    public String ping() {
        return "pong from CloudSim Plus bridge (java " + System.getProperty("java.version") + ")";
    }

    public static void main(String[] args) {
        int port = args.length > 0 ? Integer.parseInt(args[0]) : GatewayServer.DEFAULT_PORT;
        GatewayServer server = new GatewayServer(new Gateway(), port);
        server.start();
        System.out.println("GATEWAY_READY port=" + port);
        System.out.flush();
    }
}
