/*
Headless mode implementation (prevents needing GLUT)
*/
#ifndef HEADLESS_STUBS_H
#define HEADLESS_STUBS_H

#include <iostream>
#include "btBulletDynamicsCommon.h"

class DemoApplication
{
 protected:
  btDynamicsWorld* m_dynamicsWorld;
 public:
  DemoApplication() : m_dynamicsWorld(0) {}
  virtual ~DemoApplication() {}
  btDynamicsWorld* getDynamicsWorld() { return m_dynamicsWorld; }
  void setTexturing(bool) {}
  void setShadows(bool) {}
  void setCameraDistance(btScalar) {}
  void myinit() {}
  void renderme() {}
  virtual void clientMoveAndDisplay() = 0;
  virtual void displayCallback() {}
  virtual void keyboardCallback(unsigned char, int, int) {}
};

class GlutDemoApplication : public DemoApplication {};

#define GL_COLOR_BUFFER_BIT 0
#define GL_DEPTH_BUFFER_BIT 0
inline void glClear(int) {}
inline void glFlush() {}
inline void glutSwapBuffers() {}
inline void glutInit(int*, char**) {}
inline int glutmain(int, char**, int, int, const char*, DemoApplication*)
{
  std::cerr << "This is the headless build; graphics are not available." << std::endl;
  return 1;
}

#endif
