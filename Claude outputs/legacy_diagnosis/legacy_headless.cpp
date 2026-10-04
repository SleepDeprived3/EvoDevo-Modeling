// Headless, GL-free reproduction of simulation/legacy_cpp_sim/NoiseWorld.{h,cpp}.
// Physics, blueprint parsing, ANN, actuation and fitness are copied verbatim
// (including the (4/3) integer division in CreateSphere, the SensorPart x/y
// column bug, and the btAlignedObjectArray<int*> IDs user-pointer scheme).
// Only additions: optional ablation flags and an optional per-step trace.
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <cstring>
#include <cstdio>
#include <cmath>
#include "btBulletDynamicsCommon.h"
using namespace std;
#define UNITS_TO_RADS 3.141592653589793

// ---------------- ablation / instrumentation flags ----------------
static int  g_steps = 500;          // legacy: while(timeStep <= 500) -> 501 steps
static bool g_fix_ids = false;      // make IDs[i]=i so touch sensors can work
static bool g_no_motor = false;     // never enable / actuate motors
static double g_impulse = 0.4;      // setMaxMotorImpulse value
static bool g_no_linked_collide = false; // addConstraint(joint, true)
static bool g_fix_mass = false;     // use 4.0/3.0 instead of integer (4/3)
static FILE* g_trace = nullptr;

class BodyPart { public: int id; btScalar x,y,z,size;
  void readBlueprint(istringstream &r){ string v; for(int i=0;i<5;i++){ getline(r,v,',');
    if(i==0)id=stoi(v); if(i==1)x=stof(v); if(i==2)y=stof(v); if(i==3)z=stof(v); if(i==4)size=stof(v);} } };
class JointPart { public: int id, base_body, other_body; btScalar ax,ay,az,px,py,pz,lower_limit,upper_limit; bool motor;
  void readBlueprint(istringstream &r){ string v; for(int i=0;i<12;i++){ getline(r,v,',');
    if(i==0)id=stoi(v); if(i==1)base_body=stoi(v); if(i==2)other_body=stoi(v);
    if(i==3)px=stof(v); if(i==4)py=stof(v); if(i==5)pz=stof(v);
    if(i==6)ax=stof(v); if(i==7)ay=stof(v); if(i==8)az=stof(v);
    if(i==9)lower_limit=stof(v); if(i==10)upper_limit=stof(v);
    if(i==11){ if(v[0]=='T')motor=true; if(v[0]=='F')motor=false; } } } };
class SensorPart { public: int id, body_id; btScalar x,y,z;
  void readBlueprint(istringstream &r){ string v; for(int i=0;i<5;i++){ getline(r,v,',');
    if(i==0)id=stoi(v); if(i==1)body_id=stoi(v);
    if(i==3)x=stof(v); if(i==3)y=stof(v); if(i==4)z=stof(v);} } };   // verbatim legacy bug

struct World;
static World* noiseWorld;

struct World {
  btBroadphaseInterface* m_broadphase; btCollisionDispatcher* m_dispatcher; btConstraintSolver* m_solver;
  btDefaultCollisionConfiguration* m_collisionConfiguration; btDiscreteDynamicsWorld* m_dynamicsWorld;
  btCollisionShape* groundShape; btCollisionObject* fixedGround;
  btScalar stepTime = btScalar(1.)/btScalar(60.);
  btAlignedObjectArray<btRigidBody*> m_bodyparts; btAlignedObjectArray<btCollisionShape*> m_geomparts;
  btAlignedObjectArray<btHingeConstraint*> m_jointparts;
  int sensor_body_id, sensor_touches_id; btScalar body_size; const btScalar sensor_radius = .1;
  btAlignedObjectArray<btScalar> output_s2n, output_n2n, output_s2j, output_n2j; btScalar motor_command;
  int simulation_number; char io_file[1024]; btScalar gravity_value = -9.81;
  btAlignedObjectArray<BodyPart> bodys; btAlignedObjectArray<JointPart> joints; btAlignedObjectArray<SensorPart> sensors;
  btAlignedObjectArray<btAlignedObjectArray<btScalar> > weights_s2n, weights_n2n, weights_s2j, weights_n2j;
  btAlignedObjectArray<int*> IDs; btAlignedObjectArray<int> fixedIDs;
  btAlignedObjectArray<int> bodyTouches; btAlignedObjectArray<btScalar> sensorTouches; btAlignedObjectArray<btVector3> touchesPoint;
  unsigned long int timeStep; long sensorFireCount = 0; double maxAbsCommand = 0;

  template<class T> btAlignedObjectArray<T> readParts(string fn){ btAlignedObjectArray<T> L; string line; ifstream f(fn);
    while(getline(f,line)){ istringstream s(line); T p; p.readBlueprint(s); L.push_back(p);} return L; }
  btAlignedObjectArray<btAlignedObjectArray<btScalar> > readMatrix(string fn){
    btAlignedObjectArray<btAlignedObjectArray<btScalar> > m; btAlignedObjectArray<btScalar> row; string line, e; ifstream f(fn);
    while(getline(f,line)){ istringstream ls(line); while(getline(ls,e,',')) row.push_back(stof(e)); m.push_back(row); row.resize(0);} return m; }

  void* idPtr(int k){ return g_fix_ids ? (void*)&(fixedIDs[k]) : (void*)&(IDs[k]); }
  void CreateGround(int index){
    groundShape = new btStaticPlaneShape(btVector3(0,1,0),1); m_geomparts.push_back(groundShape);
    btTransform t; t.setIdentity(); t.setOrigin(btVector3(0,-1,0));
    fixedGround = new btCollisionObject(); fixedGround->setCollisionShape(groundShape); fixedGround->setWorldTransform(t);
    fixedGround->setUserPointer(idPtr(index)); m_dynamicsWorld->addCollisionObject(fixedGround); }
  void CreateSphere(int index, btScalar x, btScalar y, btScalar z, btScalar size){
    btCollisionShape* sphere = new btSphereShape(size); m_geomparts.push_back(sphere);
    btTransform tr; tr.setIdentity(); btVector3 position(x,y,z); tr.setOrigin(position);
    btScalar volume = g_fix_mass ? (4.0/3.0)*size*size*size*3.14159265359 : (4/3)*size*size*size*3.14159265359;
    btScalar density = 1.9098593171; btScalar mass = volume*density; btVector3 li(0,0,0);
    sphere->calculateLocalInertia(mass, li);
    btDefaultMotionState* ms = new btDefaultMotionState(tr);
    btRigidBody::btRigidBodyConstructionInfo rb(mass, ms, sphere, li);
    m_bodyparts.push_back(new btRigidBody(rb));
    m_bodyparts[index]->setUserPointer(idPtr(index+1));
    m_bodyparts[index]->setFriction(0.8); m_bodyparts[index]->setRollingFriction(0.5);
    m_bodyparts[index]->setActivationState(DISABLE_DEACTIVATION); m_dynamicsWorld->addRigidBody(m_bodyparts[index]); }
  btVector3 PointWorldToLocal(int b, btVector3 &p){ return m_bodyparts[b]->getCenterOfMassTransform().inverse()(p); }
  btVector3 AxisWorldToLocal(int b, btVector3 &a){ btTransform l = m_bodyparts[b]->getCenterOfMassTransform().inverse(); l.setOrigin(btVector3(0,0,0)); return l*a; }
  void CreateHinge(int index,int b1,int b2,btScalar px,btScalar py,btScalar pz,btScalar ax,btScalar ay,btScalar az,btScalar lo,btScalar hi,bool motor){
    btVector3 pos(px,py,pz), axis(ax,ay,az);
    btVector3 lp1=PointWorldToLocal(b1,pos), la1=AxisWorldToLocal(b1,axis), lp2=PointWorldToLocal(b2,pos), la2=AxisWorldToLocal(b2,axis);
    btHingeConstraint* j = new btHingeConstraint(*m_bodyparts[b1], *m_bodyparts[b2], lp1, lp2, la1, la2, true);
    j->setLimit(lo,hi); j->enableMotor(g_no_motor ? false : motor);
    m_jointparts.push_back(j); m_dynamicsWorld->addConstraint(m_jointparts[index], g_no_linked_collide); }
  void ActuateJoint(int ji, btScalar a, btScalar dt){ m_jointparts[ji]->setMaxMotorImpulse(g_impulse); m_jointparts[ji]->setMotorTarget(a, dt); }
  btAlignedObjectArray<btScalar> CalculateLayer(btAlignedObjectArray<btAlignedObjectArray<btScalar> > &M, btAlignedObjectArray<btScalar> &in){
    btAlignedObjectArray<btScalar> out; if(M.size()==0) return out;
    for(int j=0;j<M[0].size();j++){ btScalar d=0; for(int i=0;i<in.size() && i<M.size();i++) d+=in[i]*M[i][j]; out.push_back(d);} return out; }

  string fname(const char* stem){ string s(stem); s.insert(0, io_file); int i=s.find(".dat"); s.insert(i, to_string(simulation_number)); return s; }
  void init();
  void step();
  double fitness(){ btVector3 p=m_bodyparts[0]->getCenterOfMassTransform().getOrigin(); return sqrt(p.getX()*p.getX()+p.getZ()*p.getZ()); }
};

bool myContactProcessedCallback(btManifoldPoint& cp, void* body0, void* body1){
  btCollisionObject* a = static_cast<btCollisionObject*>(body0); btCollisionObject* b = static_cast<btCollisionObject*>(body1);
  int* ID1 = static_cast<int*>(a->getUserPointer()); int* ID2 = static_cast<int*>(b->getUserPointer());
  noiseWorld->bodyTouches[*ID1]=1; noiseWorld->bodyTouches[*ID2]=1;
  noiseWorld->touchesPoint[*ID1]=cp.m_localPointA; noiseWorld->touchesPoint[*ID2]=cp.m_localPointB; return true; }

void World::init(){
  noiseWorld=this; gContactProcessedCallback = myContactProcessedCallback; timeStep=0;
  m_broadphase = new btAxisSweep3(btVector3(-10000,-10000,-10000), btVector3(10000,10000,10000));
  m_collisionConfiguration = new btDefaultCollisionConfiguration(); m_dispatcher = new btCollisionDispatcher(m_collisionConfiguration);
  m_solver = new btSequentialImpulseConstraintSolver;
  m_dynamicsWorld = new btDiscreteDynamicsWorld(m_dispatcher, m_broadphase, m_solver, m_collisionConfiguration);
  m_dynamicsWorld->setGravity(btVector3(0, gravity_value, 0));
  bodys = readParts<BodyPart>(fname("b_bf_.dat")); joints = readParts<JointPart>(fname("j_bf_.dat"));
  for(int i=0;i<bodys.size()+1;i++){ IDs.push_back(0); fixedIDs.push_back(i); bodyTouches.push_back(0); touchesPoint.push_back(btVector3(0,0,0)); }
  CreateGround(0);
  CreateSphere(bodys[0].id, bodys[0].x, bodys[0].y, bodys[0].z, bodys[0].size);
  for(int i=0;i<joints.size();i++){ BodyPart b=bodys[i+1]; JointPart j=joints[i];
    CreateSphere(b.id,b.x,b.y,b.z,b.size);
    CreateHinge(j.id,j.base_body,j.other_body,j.px,j.py,j.pz,j.ax,j.ay,j.az,j.lower_limit,j.upper_limit,j.motor); }
  sensors = readParts<SensorPart>(fname("s_bf_.dat"));
  for(int i=0;i<sensors.size();i++) sensorTouches.push_back(0);
  weights_s2n=readMatrix(fname("s2n_bf_.dat")); weights_n2n=readMatrix(fname("n2n_bf_.dat"));
  weights_s2j=readMatrix(fname("s2j_bf_.dat")); weights_n2j=readMatrix(fname("n2j_bf_.dat"));
}

void World::step(){
  for(int i=0;i<bodyTouches.size();i++){ bodyTouches[i]=0; touchesPoint[i]=btVector3(0,0,0);}
  for(int i=0;i<sensorTouches.size();i++) sensorTouches[i]=0;
  m_dynamicsWorld->stepSimulation(stepTime);
  for(int i=0;i<sensors.size();i++){ sensor_body_id=sensors[i].body_id; sensor_touches_id=sensor_body_id+1;
    if(bodyTouches[sensor_touches_id]==1){ body_size=bodys[sensor_body_id].size; btVector3 &t=touchesPoint[sensor_touches_id];
      if(t.x()<=sensors[i].x*body_size+sensor_radius && t.y()<=sensors[i].y*body_size+sensor_radius && t.z()<=sensors[i].z*body_size+sensor_radius &&
         t.x()>=sensors[i].x*body_size-sensor_radius && t.y()>=sensors[i].y*body_size-sensor_radius && t.z()>=sensors[i].z*body_size-sensor_radius){
        sensorTouches[i]=1; sensorFireCount++; } } }
  output_s2n=CalculateLayer(weights_s2n,sensorTouches); output_n2n=CalculateLayer(weights_n2n,output_s2n);
  output_s2j=CalculateLayer(weights_s2j,sensorTouches); output_n2j=CalculateLayer(weights_n2j,output_n2n);
  for(int i=0;i<joints.size();i++) if(joints[i].motor && !g_no_motor){
    btScalar s2j = i<output_s2j.size()?output_s2j[i]:0, n2j = i<output_n2j.size()?output_n2j[i]:0;
    motor_command = s2j+n2j; motor_command = (2/(1+exp(-motor_command))-1); motor_command*=UNITS_TO_RADS;
    if(fabs(motor_command)>maxAbsCommand) maxAbsCommand=fabs(motor_command);
    ActuateJoint(joints[i].id, motor_command, stepTime); }
  if(g_trace){ btVector3 p=m_bodyparts[0]->getCenterOfMassPosition(); btScalar ke=0;
    for(int b=0;b<m_bodyparts.size();b++){ btRigidBody* rb=m_bodyparts[b]; btScalar m=1/rb->getInvMass();
      ke += 0.5*m*rb->getLinearVelocity().length2(); btVector3 w=rb->getAngularVelocity(); btVector3 I=rb->getInvInertiaDiagLocal(); I=btVector3(I.x()?1/I.x():0,I.y()?1/I.y():0,I.z()?1/I.z():0); ke+=0.5*(I.x()*w.x()*w.x()+I.y()*w.y()*w.y()+I.z()*w.z()*w.z()); }
    btScalar pe=0; for(int b=0;b<m_bodyparts.size();b++){ btRigidBody* rb=m_bodyparts[b]; pe += (1/rb->getInvMass())*fabs(gravity_value)*(rb->getCenterOfMassPosition().y()-bodys[b].size); }
    fprintf(g_trace, "%lu,%f,%f,%f,%f,%f", timeStep, p.x(), p.y(), p.z(), ke, pe);
    for(int j=0;j<m_jointparts.size();j++) fprintf(g_trace, ",%f", m_jointparts[j]->getHingeAngle());
    int s=0; for(int i=0;i<sensorTouches.size();i++) s+= (int)sensorTouches[i]; fprintf(g_trace, ",%d\n", s); }
  timeStep++;
}

int main(int argc, char** argv){
  World w; const char* trace=nullptr;
  for(int i=1;i<argc;i++){ char* s=argv[i];
    if(s[0]=='-' && s[1]=='f') strcpy(w.io_file, s+2);
    else if(s[0]=='-' && s[1]=='n') sscanf(s, "-n%d", &w.simulation_number);
    else if(s[0]=='-' && s[1]=='g') { float g; sscanf(s, "-g%f", &g); w.gravity_value=g; }
    else if(!strcmp(s,"--fix-ids")) g_fix_ids=true;
    else if(!strcmp(s,"--no-motor")) g_no_motor=true;
    else if(!strcmp(s,"--no-linked-collide")) g_no_linked_collide=true;
    else if(!strcmp(s,"--fix-mass")) g_fix_mass=true;
    else if(!strncmp(s,"--impulse=",10)) g_impulse=atof(s+10);
    else if(!strncmp(s,"--steps=",8)) g_steps=atoi(s+8);
    else if(!strncmp(s,"--trace=",8)) trace=s+8; }
  if(trace) g_trace=fopen(trace,"w");
  w.init();
  while(w.timeStep <= (unsigned long)g_steps) w.step();
  double fit=w.fitness();
  string out=w.fname("sim_.dat"); ofstream f(out); f<<fit<<endl; f.close();
  printf("fitness=%f sensor_fires=%ld max_abs_cmd=%f bodies=%d joints=%d\n", fit, w.sensorFireCount, w.maxAbsCommand, w.bodys.size(), w.joints.size());
  if(g_trace) fclose(g_trace);
  return 0;
}
